import pickle
import numpy as np
from tqdm import tqdm
import torch
from .utils import CycleIndex
import os
import pandas as pd


class Dataset:
    def __init__(self, args) -> None:
        # read data
        is_mimic_dataset = args.dataset.startswith('mimic_iv')

        cv_path = f'../data/processed/{args.dataset}_cv.pkl'
        events, oc, cv_splits = pickle.load(open(cv_path, 'rb'))
        split = cv_splits[args.fold - 1]
        train_ids, val_ids, test_ids = split['train_ids'], split['val_ids'], split['test_ids']
        data = events

        args.logger.write('\nUsing full predefined splits (no subsampling)')
        args.logger.write('\nPreparing dataset '+args.dataset)
        static_varis = self.get_static_varis(args.dataset)

        data['value']  = pd.to_numeric(data['value'],  errors='coerce')
        data['minute'] = pd.to_numeric(data['minute'], errors='coerce')

        # 1) Drop rows with non-finite VALUE (static or dynamic)
        before = len(data)
        data = data[np.isfinite(data['value'])]
        dropped_val = before - len(data)

        # 2) For MINUTE: drop non-finite only on dynamic vars; for static vars, fill 0
        is_static = data['variable'].isin(static_varis)
        dyn_mask  = ~is_static

        bad_min_dyn = dyn_mask & ~np.isfinite(data['minute'])
        bad_min_stat = is_static & ~np.isfinite(data['minute'])

        drop_min = bad_min_dyn.sum()
        fill_min = bad_min_stat.sum()

        # Drop dynamic rows with bad minute
        if drop_min:
            data = data.loc[~bad_min_dyn]

        # Fill static rows with minute = 0 (they're not used for timing anyway)
        if fill_min:
            data.loc[bad_min_stat, 'minute'] = 0

        args.logger.write(
            f"[CLEAN] Dropped {dropped_val} rows with non-finite value; "
            f"dropped {drop_min} dynamic rows with bad minute; "
            f"filled {fill_min} static rows' minute with 0"
        )


        if is_mimic_dataset:
            # Filter labeled data in first 24h and fill missing age for old patients.
            data = data.loc[(data.minute>=0)&(data.minute<=24*60)]
            data.loc[(data.variable=='Age')&(data.value>200), 'value'] = 91.4
            
        # keep variables seen in training set only
        train_variables = data.loc[data.ts_id.isin(train_ids)].variable.unique()
        all_variables = data.variable.unique()
        delete_variables = np.setdiff1d(all_variables, train_variables)
        args.logger.write('Removing variables not in training set: '+str(delete_variables))
        data = data.loc[data.variable.isin(train_variables)]
        curr_ids = data.ts_id.unique()
        train_ids = np.intersect1d(train_ids, curr_ids)
        val_ids = np.intersect1d(val_ids, curr_ids)
        test_ids = np.intersect1d(test_ids, curr_ids)
        args.logger.write('# train, val, test TS: '+str([len(train_ids), len(val_ids), len(test_ids)]))
        sup_ts_ids = np.concatenate((train_ids, val_ids, test_ids))
        ts_id_to_ind = {ts_id:i for i,ts_id in enumerate(sup_ts_ids)}
        data = data.loc[data.ts_id.isin(sup_ts_ids)]
        data['ts_ind'] = data['ts_id'].map(ts_id_to_ind)

        # Get y and N
        oc = oc.loc[oc.ts_id.isin(sup_ts_ids)]
        oc['ts_ind'] = oc['ts_id'].map(ts_id_to_ind)
        oc = oc.sort_values(by='ts_ind')
        y = np.array(oc['in_hospital_mortality'])
        N = len(sup_ts_ids)

        # To save
        self.N = N
        self.y = y
        self.args = args
        self.static_varis = static_varis
        self.splits = {'train':[ts_id_to_ind[i] for i in train_ids],
                       'val':[ts_id_to_ind[i] for i in val_ids],
                       'test':[ts_id_to_ind[i] for i in test_ids]}
        self.splits['eval_train'] = self.splits['train'][:2000]
        self.train_cycler = CycleIndex(self.splits['train'], args.train_batch_size)

        num_train = len(train_ids)
        num_train_pos = int(y[self.splits['train']].sum())
        num_train_neg = num_train - num_train_pos

        if num_train_pos == 0:
            args.logger.write('[WARN] Train split has 0 positives; using pos_class_weight=1.0')
            args.pos_class_weight = 1.0
        else:
            args.pos_class_weight = num_train_neg / float(num_train_pos)

        # Optional: log class balance
        p = num_train_pos / max(1, num_train)
        args.logger.write(f'pos class weight: {args.pos_class_weight:.4f} (train pos rate={p:.4f})')
        
        args.logger.write('pos class weight: '+str(args.pos_class_weight))
        args.logger.write('% pos class in train, val, test splits: '
                          +str([num_train_pos/num_train, 
                                y[self.splits['val']].sum()/len(val_ids),
                                y[self.splits['test']].sum()/len(test_ids)]))
        
        # Get static data with missingness indicator.
        data = self.get_static_data(data)

        # Trim to max len.
        if args.model_type in ['strats', 'istrats']:
            data = data.sample(frac=1, random_state=self.args.seed)
            data = data.groupby('ts_id').head(args.max_obs)
        elif args.model_type in ['grud', 'interpnet']:
            timestamps = data[['ts_id','minute']].drop_duplicates().sample(frac=1, random_state=self.args.seed)
            timestamps = timestamps.groupby('ts_id').head(args.max_timesteps)
            data = data.merge(timestamps, on=['ts_id','minute'], how='inner')

        # normalize if not aggregating, also get max_minute for strats
        args.finetune = args.load_ckpt_path is not None
        if args.finetune:
            pt_var_path = os.path.join(os.path.dirname(args.load_ckpt_path), 
                                       'pt_saved_variables.pkl')
            variables, means_stds, max_minute = pickle.load(open(pt_var_path,'rb'))
        if args.model_type in ['strats','istrats','grud','interpnet']:
            if not(args.finetune):
                means_stds = data.loc[data.ts_id.isin(train_ids)].groupby(
                                    'variable').agg({'value':['mean', 'std']})
                means_stds.columns = [col[1] for col in means_stds.columns]
                means_stds['std'] = means_stds['std'].fillna(1.0)
                means_stds.loc[means_stds['std']==0, 'std'] = 1.0
                max_minute = data['minute'].max()
            data = data.merge(means_stds.reset_index(), on='variable', how='left')
            data['value'] = (data['value']-data['mean'])/data['std']
            
        # prepare time series inputs
        if not(args.finetune):
            variables = data.variable.unique()
        var_to_ind = {v:i for i,v in enumerate(variables)}
        V = len(variables)
        args.V = V
        args.logger.write('# TS variables: '+str(V))
       
        
        if args.model_type in ['gru', 'tcn', 'sand']:
          
            # Limit and aggregate observations to hourly intervals.
            max_hours = getattr(args, 'max_hours', 24)
            max_minutes = max_hours * 60
            data = data.loc[(data['minute'] >= 0) & (data['minute'] <= max_minutes)]

            data = data.copy()
            data['raw_minute'] = data['minute'].astype(int).clip(lower=0)
            data['minute'] = np.floor_divide(data['raw_minute'], 60)
            data = data.sort_values(['ts_id', 'variable', 'minute', 'raw_minute'])
            data = data.drop_duplicates(['ts_id', 'variable', 'minute'], keep='last')
            T = int(data['minute'].max()) + 1 if len(data) else 1
            args.T = T
            args.logger.write(f'# intervals (hours): {T}')

            # Build value, observation, and time-since-observation tensors.
            values = np.zeros((N, T, V), dtype=np.float32)
            obs    = np.zeros((N, T, V), dtype=np.float32)

            for row in tqdm(data.itertuples()):
                vind  = var_to_ind[row.variable]
                tstep = int(row.minute)
                val   = float(row.value)
                # skip if still not finite
                if not np.isfinite(val):
                    continue
                values[row.ts_ind, tstep, vind] = val
                obs[row.ts_ind, tstep, vind]    = 1.0

            delta = np.zeros((N, T, V), dtype=np.float32)
            delta[:, 0, :] = obs[:, 0, :]
            for t in range(1, T):
                delta[:, t, :] = (1.0 - obs[:, t, :]) * (1.0 + delta[:, t - 1, :])
            delta = delta / max(1, T)

            # Fit imputation and normalization statistics on training data only.
            train_ind = self.splits['train']
            denom = obs[train_ind].sum(axis=(0, 1))             
            denom = np.where(denom == 0, 1.0, denom)            
            num   = (values[train_ind] * obs[train_ind]).sum(axis=(0, 1))  
            # If any num was NaN (shouldn't now), fix it to 0
            num   = np.nan_to_num(num, nan=0.0, posinf=0.0, neginf=0.0)
            means = num / denom                                 

            values = values * obs + (1.0 - obs) * means.reshape((1, 1, V))

            m = values[train_ind].mean(axis=(0, 1), keepdims=True)
            s = values[train_ind].std(axis=(0, 1), keepdims=True)
            s = np.where(s == 0, 1.0, s)
            values = (values - m) / s

            self.X = np.concatenate((values, obs, delta), axis=-1)

            def _np_assert_finite(name, arr):
                if not np.isfinite(arr).all():
                    n_nan = np.isnan(arr).sum()
                    n_inf = np.isinf(arr).sum()
                    raise ValueError(f'{name} non-finite: nan={n_nan}, inf={n_inf}')
            _np_assert_finite('values', values)
            _np_assert_finite('obs',    obs)
            _np_assert_finite('delta',  delta)
            _np_assert_finite('X',      self.X)
                
        elif args.model_type in ['strats', 'istrats']:
            values = [[] for i in range(N)]
            times = [[] for i in range(N)]
            varis = [[] for i in range(N)]
            data['minute'] = data['minute']/max_minute*2-1
            for row in data.itertuples():
                values[row.ts_ind].append(row.value)
                times[row.ts_ind].append(row.minute)
                varis[row.ts_ind].append(var_to_ind[row.variable])
            self.values, self.times, self.varis = values, times, varis
        elif args.model_type in ['grud','interpnet']:
            if args.model_type=='grud':
                deltas = [np.zeros((0, V)) for i in range(N)]
            elif args.model_type=='interpnet':
                times = [[] for i in range(N)]
                holdout_masks = [np.zeros((0, V)) for i in range(N)]
            values = [np.zeros((0, V)) for i in range(N)]
            mask = [np.zeros((0, V)) for i in range(N)]
            for ts_ind, curr_data in data.groupby('ts_ind'):
                curr_times = sorted(list(curr_data.minute.unique()))
                time2idx = {t:i for i,t in enumerate(curr_times)}
                T = len(curr_times)
                curr_values, curr_mask = np.zeros((T,V)),np.zeros((T,V))
                for row in curr_data.itertuples():
                    time_idx = time2idx[row.minute]
                    vind = var_to_ind[row.variable]
                    curr_values[time_idx, vind] = row.value
                    curr_mask[time_idx, vind] = 1
                if args.model_type=='grud':
                    curr_delta = np.zeros((T,V))
                    for t in range(1,T):
                        curr_delta[t,:] = curr_times[t]-curr_times[t-1] \
                                        + (1-curr_mask[t-1])*curr_delta[t-1,:]
                    deltas[ts_ind] = curr_delta/(24*60*60) 
                elif args.model_type=='interpnet':
                    times[ts_ind] = list(np.array(curr_times)/60) 
                    curr_mask[0,:] = 1
                    hmask = np.copy(curr_mask)
                    for j in range(args.V):
                        obs_time_indices = np.argwhere(curr_mask[:,j]).reshape(-1)
                        num_to_mask = int(0.2*len(obs_time_indices))
                        if num_to_mask>0:
                            to_mask = np.random.choice(obs_time_indices, num_to_mask, replace=False)
                            hmask[to_mask,j] = 0
                    holdout_masks[ts_ind] = hmask
                values[ts_ind] = curr_values
                mask[ts_ind] = curr_mask
            self.values, self.mask = values, mask
            if args.model_type=='grud':
                self.deltas = deltas
            elif args.model_type=='interpnet':
                self.times = times
                self.holdout_masks = holdout_masks
        
    def get_static_varis(self, dataset):
        if dataset.startswith('mimic_iv'):
            static_varis = ['Age', 'Gender']
        elif dataset=='physionet_2012':
            static_varis = ['Age', 'Gender', 'Height', 'ICUType_1',
                            'ICUType_2', 'ICUType_3', 'ICUType_4']
        return static_varis

    def get_static_data(self, data):
                # Get static data with missingness indicator.
        static_ii = data.variable.isin(self.static_varis)
        static_data = data.loc[static_ii]
        data = data.loc[~static_ii] # remove static vars from data
        static_var_to_ind = {v:i for i,v in enumerate(self.static_varis)}
        D = len(static_var_to_ind)
        if self.args.dataset=='physionet_2012':
            D+=2
            self.static_varis += ['Gender_missing', 'Height_missing']
        demo = np.zeros((self.N, D))
        for row in tqdm(static_data.itertuples()):
            var_ind = static_var_to_ind[row.variable]
            demo[row.ts_ind, var_ind] = row.value
            if self.args.dataset=='physionet_2012':
                if row.variable=='Gender':
                    demo[row.ts_ind, D-2] = 1
                elif row.variable=='Height':
                    demo[row.ts_ind, D-1] = 1
        # mean fill missing static values
        if self.args.dataset=='physionet_2012':
            static_data_train = static_data.loc[static_data.ts_ind.isin(self.splits['train'])]
            gender_mean = static_data_train.loc[static_data_train.variable=='Gender']['value'].mean()
            height_mean = static_data_train.loc[static_data_train.variable=='Height']['value'].mean()
            del static_data_train
            gender_mask = (1-demo[:,D-2]).astype(bool)
            demo[gender_mask, static_var_to_ind['Gender']] = gender_mean
            height_mask = (1-demo[:,D-1]).astype(bool)
            demo[height_mask, static_var_to_ind['Height']] = height_mean
        # Normalize static data.
        train_ind = self.splits['train']
        means = demo[train_ind].mean(axis=0, keepdims=True)
        stds = demo[train_ind].std(axis=0, keepdims=True)
        stds = (stds==0) + (stds>0)*stds
        demo = (demo-means)/stds
        self.args.logger.write('# static features: '+str(D))
        # to save
        self.demo = demo
        self.args.D = D
        return data


    def get_batch(self, ind=None):
        if ind is None:
            ind = self.train_cycler.get_batch_ind()
        if self.args.model_type in ['strats', 'istrats']:
            return self.get_batch_strats(ind)
        elif self.args.model_type=='grud':
            return self.get_batch_grud(ind)
        elif self.args.model_type=='interpnet':
            return self.get_batch_interpnet(ind)
        elif self.args.model_type in ['gru', 'tcn', 'sand']:
            return {'ts':torch.FloatTensor(self.X[ind]),
                    'demo':torch.FloatTensor(self.demo[ind]), 
                    'labels':torch.FloatTensor(self.y[ind])}
        
        
    def get_batch_grud(self, ind):
        deltas = [self.deltas[i] for i in ind]
        values = [self.values[i] for i in ind]
        masks = [self.mask[i] for i in ind]
        num_timestamps = np.array(list(map(len, deltas)))
        max_timestamps = max(num_timestamps)
        pad_lens = max_timestamps-num_timestamps
        V = self.args.V
        pad_mats = [np.zeros((l,V)) for l in pad_lens]
        deltas = torch.FloatTensor(np.stack([np.concatenate((delta,pad), axis=0) 
                                    for delta,pad in zip(deltas,pad_mats)]))
        values = torch.FloatTensor(np.stack([np.concatenate((delta,pad), axis=0) 
                                    for delta,pad in zip(values,pad_mats)]))
        masks = torch.FloatTensor(np.stack([np.concatenate((delta,pad), axis=0) 
                                    for delta,pad in zip(masks,pad_mats)]))
        return {'delta_t':deltas, 'x_t':values, 'm_t':masks, 
                'seq_len':torch.LongTensor(num_timestamps),
                'demo':torch.FloatTensor(self.demo[ind]), 
                'labels':torch.FloatTensor(self.y[ind])}
    
    def get_batch_interpnet(self, ind):
        times = [self.times[i] for i in ind]
        values = [self.values[i] for i in ind]
        masks = [self.mask[i] for i in ind]
        hmasks = [self.holdout_masks[i] for i in ind]

        num_timestamps = np.array(list(map(len, times)))
        max_timestamps = max(num_timestamps)
        pad_lens = max_timestamps-num_timestamps
        V = self.args.V
        pad_mats = [np.zeros((l,V)) for l in pad_lens]
        hmasks = torch.FloatTensor(np.stack([np.concatenate((delta,pad), axis=0) 
                                    for delta,pad in zip(hmasks,pad_mats)]))
        values = torch.FloatTensor(np.stack([np.concatenate((delta,pad), axis=0) 
                                    for delta,pad in zip(values,pad_mats)]))
        masks = torch.FloatTensor(np.stack([np.concatenate((delta,pad), axis=0) 
                                    for delta,pad in zip(masks,pad_mats)]))
        times = torch.FloatTensor([t+[0]*p for t,p in zip(times, pad_lens)])
        return {'t':times, 'x':values, 'm':masks, 'h':hmasks,
                'demo':torch.FloatTensor(self.demo[ind]), 
                'labels':torch.FloatTensor(self.y[ind])}


    def get_batch_strats(self, ind):
        demo = torch.FloatTensor(self.demo[ind]) # N,D
        num_obs = [len(self.values[i]) for i in ind]
        max_obs = max(num_obs)
        pad_lens = max_obs-np.array(num_obs)
        values = [self.values[i]+[0]*(l) for i,l in zip(ind,pad_lens)]
        times = [self.times[i]+[0]*(l) for i,l in zip(ind,pad_lens)]
        varis = [self.varis[i]+[0]*(l) for i,l in zip(ind,pad_lens)]
        values, times = torch.FloatTensor(values), torch.FloatTensor(times)
        varis = torch.IntTensor(varis)
        obs_mask = [[1]*l1+[0]*l2 for l1,l2 in zip(num_obs,pad_lens)]
        obs_mask = torch.IntTensor(obs_mask)
        return {'values':values, 'times':times, 'varis':varis,
                'obs_mask':obs_mask, 'demo':demo,
                'labels':torch.FloatTensor(self.y[ind])}

        
            
            


