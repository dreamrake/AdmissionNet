from tqdm import tqdm
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score, confusion_matrix, accuracy_score
import numpy as np

class Evaluator:
    def __init__(self, args):
        self.args = args

    def _compute_metrics(self, true, pred):
        precision, recall, _ = precision_recall_curve(true, pred)
        pr_auc = auc(recall, precision)
        minrp = np.minimum(precision, recall).max()
        pred_binary = (pred > 0.5).astype(int)
        f1 = f1_score(true.astype(int), pred_binary)
        roc_auc = roc_auc_score(true, pred)
        acc = accuracy_score(true.astype(int), pred_binary)
        return {
            'auroc': roc_auc,
            'auprc': pr_auc,
            'accuracy': acc,
            'minrp': minrp,
            'f1': f1,
        }

    def evaluate(self, model, dataset, split, train_step, return_outputs=False):
        self.args.logger.write('\nEvaluating on split = '+split)
        eval_ind = dataset.splits[split]
        num_samples = len(eval_ind)
        model.eval()

        pbar = tqdm(range(0,num_samples,self.args.eval_batch_size),
                    desc='running forward pass')
        true, pred = [], []
        for start in pbar:
            batch_ind = eval_ind[start:min(num_samples,
                                           start+self.args.eval_batch_size)]
            batch = dataset.get_batch(batch_ind)
            true.append(batch['labels'])
            del batch['labels']
            batch = {k:v.to(self.args.device) for k,v in batch.items()}
            with torch.no_grad():
                pred.append(model(**batch).cpu())

        true, pred = torch.cat(true), torch.cat(pred)
        if pred.numel() == 0 or true.numel() == 0:
            self.args.logger.write(f"\n[WARNING] Skipping evaluation — no valid predictions in {split} split.")
            result = {'auroc': np.nan, 'auprc': np.nan, 'accuracy': np.nan, 'minrp': np.nan, 'f1': np.nan}
            if return_outputs:
                result['true'] = np.array([], dtype=int)
                result['pred'] = np.array([], dtype=float)
            return result
        valid_mask = ~torch.isnan(pred) & ~torch.isnan(true)

        if valid_mask.sum() == 0:
            self.args.logger.write(f"\n[WARNING] No valid (non-NaN) predictions on {split}, skipping metrics.")
            result = {'auroc': np.nan, 'auprc': np.nan, 'accuracy': np.nan, 'minrp': np.nan, 'f1': np.nan}
            if return_outputs:
                result['true'] = np.array([], dtype=int)
                result['pred'] = np.array([], dtype=float)
            return result

        pred = pred[valid_mask].cpu().numpy()
        true = true[valid_mask].cpu().numpy()

        try:
            result = self._compute_metrics(true, pred)
        except Exception as e:
            self.args.logger.write(f"\n[WARNING] Evaluation failed due to error: {e}")
            result = {'auroc': np.nan, 'auprc': np.nan, 'accuracy': np.nan, 'minrp': np.nan, 'f1': np.nan}
        if train_step is not None:
            self.args.logger.write('Result on '+split+' split at train step '
                              +str(train_step)+': '+str(result))
        if return_outputs:
            result['true'] = true
            result['pred'] = pred
        return result

