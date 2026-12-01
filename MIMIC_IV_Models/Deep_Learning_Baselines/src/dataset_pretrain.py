import pickle
import numpy as np
from .utils import CycleIndex
import torch
from MIMIC_IV_Models.Deep_Learning_Baselines.src.dataset import Dataset
import os
import pandas as pd

class PretrainDataset(Dataset):
    def __init__(self, args):
        # read data
        filepath = '../data/processed/'+args.dataset+'_cv.pkl'
        data, _, cv_splits = pickle.load(open(filepath,'rb'))
        split = cv_splits[args.fold - 1]
        train_ids = np.asarray(split['train_ids'])
        val_ids = np.asarray(split['val_ids'])
        test_ids = np.asarray(split['test_ids'])
        args.logger.write('\nPreparing dataset '+args.dataset)
        data['value'] = pd.to_numeric(data['value'], errors='coerce')
        data['minute'] = pd.to_numeric(data['minute'], errors='coerce')
        before = len(data)
        data = data.loc[np.isfinite(data['value']) & np.isfinite(data['minute'])].copy()
        args.logger.write(f'\nDropped {before - len(data)} rows with non-finite values or times')
        static_varis = self.get_static_varis(args.dataset)
        if args.dataset.startswith('mimic_iv'):
            data = data.loc[(data.minute>=0)&(data.minute<=5*24*60)]
            data.loc[(data.variable=='Age')&(data.value>200), 'value'] = 91.4
            self.max_minute = 24*60
        elif args.dataset=='physionet_2012':
            self.max_minute = 48*60
            
        # Keep the supervised fold boundaries so pretraining never sees test patients.
        data = data.loc[~data.ts_id.isin(test_ids)]

        # keep variables seen in training set only
        train_variables = data.loc[data.ts_id.isin(train_ids)].variable.unique()
        all_variables = data.variable.unique()
        delete_variables = np.setdiff1d(all_variables, train_variables)
        args.logger.write('Removing variables not in training set: '+str(delete_variables))
        data = data.loc[data.variable.isin(train_variables)]
        val_ids = data.loc[data.ts_id.isin(val_ids)].ts_id.unique()
        args.logger.write('# train, val TS: '+str([len(train_ids), len(val_ids)]))
        unsup_ts_ids = np.concatenate((train_ids, val_ids))
        ts_id_to_ind = {ts_id:i for i,ts_id in enumerate(unsup_ts_ids)}
        data['ts_ind'] = data['ts_id'].map(ts_id_to_ind)
        N = len(unsup_ts_ids)

        # to save
        self.N = N
        self.args = args
        self.static_varis = static_varis
        self.splits = {'train':[ts_id_to_ind[i] for i in train_ids],
                       'val':[ts_id_to_ind[i] for i in val_ids]}
        
        # Get static data with missingness indicator.
        data = self.get_static_data(data)

        # normalize ts variables
        means_stds = data.loc[data.ts_id.isin(train_ids)].groupby(
                                'variable').agg({'value':['mean', 'std']})
        means_stds.columns = [col[1] for col in means_stds.columns]
        means_stds['std'] = means_stds['std'].fillna(1.0)
        means_stds.loc[means_stds['std']==0, 'std'] = 1.0
        data = data.merge(means_stds.reset_index(), on='variable', how='left')
        data['value'] = (data['value']-data['mean'])/data['std']

        # prepare time series inputs
        variables = data.variable.unique()
        pickle.dump([variables, means_stds, self.max_minute], 
                    open(os.path.join(args.output_dir, 'pt_saved_variables.pkl'),'wb'))
        var_to_ind = {v:i for i,v in enumerate(variables)}
        V = len(variables)
        args.V = V
        args.logger.write('# TS variables: '+str(V))
        values = [[] for i in range(N)]
        times = [[] for i in range(N)]
        varis = [[] for i in range(N)]
        data = data.sample(frac=1, random_state=self.args.seed).sort_values(by='minute')
        for row in data.itertuples():
            values[row.ts_ind].append(row.value)
            times[row.ts_ind].append(row.minute)
            varis[row.ts_ind].append(var_to_ind[row.variable])
        self.values, self.times, self.varis = values, times, varis

        # Keep cutoffs after 12 hours only when the following two hours contain a target.
        self.timestamps = []
        for patient_times in self.times:
            unique_times = np.array(sorted(set(patient_times)))
            valid_cutoffs = unique_times[:-1][
                (unique_times[:-1] >= 720)
                & (unique_times[1:] <= unique_times[:-1] + 120)
            ]
            self.timestamps.append(valid_cutoffs)
        delete = [i for i in range(self.N) if len(self.timestamps[i])==0]
        self.splits = {k:np.setdiff1d(v,delete).tolist() for k,v in self.splits.items()}
        self.train_cycler = CycleIndex(self.splits['train'], args.train_batch_size)
        self.V = args.V
        self.max_obs = args.max_obs

    def get_batch(self, ind=None):
        if ind is None:
            ind = self.train_cycler.get_batch_ind()
        bsz = len(ind)
        input_values = []
        input_times = []
        input_varis = []
        forecast_values = torch.zeros((bsz,self.V))
        forecast_mask = torch.zeros((bsz,self.V), dtype=torch.int)
        for b,i in enumerate(ind):
            t1 = np.random.choice(self.timestamps[i]) # minutes
            curr_times = self.times[i]
            for ix in range(len(curr_times)-1,-1,-1):
                if curr_times[ix]==t1:
                    t1_ix = ix+1 # start of prediction window
                    break
            t0_ix = max(0,t1_ix-self.max_obs)
            if self.args.dataset.startswith('mimic_iv'): # obs window max length is 24 hrs
                while curr_times[t0_ix]<t1-self.max_minute:
                    t0_ix += 1
            if self.args.dataset.startswith('mimic_iv') and t1>self.max_minute: # shift times
                diff = t1-self.max_minute
                input_times.append(list(np.array(self.times[i][t0_ix:t1_ix])-diff))
            else:
                input_times.append(self.times[i][t0_ix:t1_ix])
            input_values.append(self.values[i][t0_ix:t1_ix])
            input_varis.append(self.varis[i][t0_ix:t1_ix])
            t2 = t1+120 # prediction window is 2 hrs
            t2_ix = np.searchsorted(curr_times, t2, side='right')
            curr_varis = self.varis[i]
            curr_values = self.values[i]
            for ix in range(t2_ix-1,t1_ix-1,-1):
                vari = curr_varis[ix]
                val = curr_values[ix]
                forecast_mask[b,vari] = 1
                forecast_values[b,vari] = val

        num_obs = list(map(len, input_values))
        max_obs = max(num_obs)
        pad_lens = max_obs-np.array(num_obs)
        values = [x+[0]*(l) for x,l in zip(input_values,pad_lens)]
        times = [x+[0]*(l) for x,l in zip(input_times,pad_lens)]
        varis = [x+[0]*(l) for x,l in zip(input_varis,pad_lens)]
        values, times = torch.FloatTensor(values), torch.FloatTensor(times)
        times = times/self.max_minute*2-1
        varis = torch.IntTensor(varis)
        obs_mask = [[1]*l1+[0]*l2 for l1,l2 in zip(num_obs,pad_lens)]
        obs_mask = torch.IntTensor(obs_mask)
        return {'values':values, 'times':times, 'varis':varis,
            'obs_mask':obs_mask, 
                'demo':torch.FloatTensor(self.demo[ind]),
                'forecast_values':forecast_values,
            'forecast_mask':forecast_mask}




        





            

            