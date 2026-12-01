import argparse
import os
import subprocess
import sys
from MIMIC_IV_Models.Deep_Learning_Baselines.src.utils import Logger, set_all_seeds
import torch
import torch.backends.cudnn as cudnn
from MIMIC_IV_Models.Deep_Learning_Baselines.src.dataset_pretrain import PretrainDataset
from MIMIC_IV_Models.Deep_Learning_Baselines.src.dataset import Dataset
from MIMIC_IV_Models.Deep_Learning_Baselines.src.modeling_strats import Strats
from MIMIC_IV_Models.Deep_Learning_Baselines.src.modeling_gru import GRU_TS
from MIMIC_IV_Models.Deep_Learning_Baselines.src.modeling_tcn import TCN_TS
from MIMIC_IV_Models.Deep_Learning_Baselines.src.modeling_sand import SAND
from MIMIC_IV_Models.Deep_Learning_Baselines.src.modeling_grud import GRUD_TS
from MIMIC_IV_Models.Deep_Learning_Baselines.src.modeling_interpnet import InterpNet
import numpy as np
from tqdm import tqdm
from torch.optim import AdamW
from MIMIC_IV_Models.Deep_Learning_Baselines.src.models import count_parameters
from MIMIC_IV_Models.Deep_Learning_Baselines.src.evaluator import Evaluator
from MIMIC_IV_Models.Deep_Learning_Baselines.src.evaluator_pretrain import PretrainEvaluator
import time


BOOTSTRAP_SAMPLES = 5000
BOOTSTRAP_ALPHA = 0.95


def bootstrap_confidence_intervals(evaluator, pooled_true, pooled_pred,
                                   n_bootstrap=BOOTSTRAP_SAMPLES,
                                   alpha=BOOTSTRAP_ALPHA,
                                   seed=42):
    pooled_true = np.asarray(pooled_true).astype(int)
    pooled_pred = np.asarray(pooled_pred).astype(float)

    if pooled_true.size == 0:
        raise ValueError('No held-out predictions have been collected for bootstrapping.')

    rng = np.random.default_rng(seed)
    lower_q = (1 - alpha) / 2
    upper_q = 1 - lower_q
    metric_names = ['auroc', 'auprc', 'accuracy', 'minrp', 'f1']
    bootstrap_metrics = {metric_name: [] for metric_name in metric_names}

    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, pooled_true.size, size=pooled_true.size)
        sample_true = pooled_true[sample_idx]
        sample_pred = pooled_pred[sample_idx]

        if np.unique(sample_true).size < 2:
            continue

        metrics = evaluator._compute_metrics(sample_true, sample_pred)
        for metric_name, metric_value in metrics.items():
            bootstrap_metrics[metric_name].append(metric_value)

    ci_summary = {}
    for metric_name, values in bootstrap_metrics.items():
        values = np.asarray(values, dtype=float)
        ci_summary[metric_name] = {
            'mean': float(np.mean(values)),
            'ci_lower': float(np.quantile(values, lower_q)),
            'ci_upper': float(np.quantile(values, upper_q)),
            'n_bootstrap_valid': int(values.size),
        }

    return ci_summary


def parse_args() -> argparse.Namespace:
    """Function to parse arguments."""
    parser = argparse.ArgumentParser()

    # dataset related arguments
    parser.add_argument('--dataset', type=str, default='physionet_2012')
    parser.add_argument('--train_frac', type=float, default=0.5)
    parser.add_argument('--run', type=str, default='1o10')

    # model related arguments
    parser.add_argument('--model_type', type=str, default='strats',
                        choices=['gru','tcn','sand','grud','interpnet',
                                 'strats','istrats'])
    parser.add_argument('--load_ckpt_path', type=str, default=None)
    parser.add_argument(
        '--pretrained_dir', type=str, default=None,
        help='Directory containing fold1 ... fold10 STraTS pretraining outputs.'
    )
    parser.add_argument(
        '--pretrain_then_finetune', action='store_true',
        help='Run fold-specific STraTS pretraining followed by mortality fine-tuning.'
    )
    parser.add_argument('--pretrain_lr', type=float, default=None)
    parser.add_argument('--pretrain_max_epochs', type=int, default=None)
    ##  strats and istrats
    parser.add_argument('--max_obs', type=int, default=880)
    parser.add_argument('--hid_dim', type=int, default=32)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--attention_dropout', type=float, default=0.2)
    ## gru: hid_dim, dropout
    ## tcn: dropout, filters=hid_dim
    parser.add_argument('--kernel_size', type=int, default=4)
    ## sand: num_layers, hid_dim, num_heads, dropout
    parser.add_argument('--r', type=int, default=24)
    parser.add_argument('--M', type=int, default=12)
    ## grud: hid_dim, dropout
    parser.add_argument('--max_timesteps', type=int, default=880)
    ## interpnet: hid_dim
    parser.add_argument('--hours_look_ahead', type=int, default=24)
    parser.add_argument('--ref_points', type=int, default=24)

    # training/eval realated arguments
    parser.add_argument('--pretrain', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--output_dir_prefix', type=str, default='')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--train_batch_size', type=int, default=16)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--eval_batch_size', type=int, default=32)
    parser.add_argument('--print_train_loss_every', type=int, default=100)
    parser.add_argument('--validate_after', type=int, default=-1)
    parser.add_argument('--validate_every', type=int, default=None)
    parser.add_argument('--fold', type=int, default=1, help='unused when running all folds')
    parser.add_argument('--gpu_id', type=int, default=int(os.environ.get('ADMISSIONNET_GPU_ID', '1')),
                        help='CUDA device index to use when multiple GPUs are available')
    parser.add_argument(
    '--max_hours', type=int, default=24,
    help='Max hours from admission to include for dense models (gru/tcn/sand)')

    args = parser.parse_args()
    return args


def set_output_dir(args: argparse.Namespace) -> None:
    """Function to automatically set output dir 
    if it is not passed in args."""
    if args.output_dir is None:
        if args.pretrain:
            args.output_dir = '../outputs/'+args.dataset+'/'+args.output_dir_prefix+'pretrain/'
        else:
            if args.load_ckpt_path is not None:
                args.output_dir_prefix = 'finetune_'+args.output_dir_prefix
            args.output_dir = '../outputs/'+args.dataset+'/'+args.output_dir_prefix
            args.output_dir += args.model_type 
            if args.model_type=='strats':
                for param in ['num_layers', 'hid_dim', 'num_heads', 'dropout', 'attention_dropout', 'lr']:
                    args.output_dir += ','+param+':'+str(getattr(args, param))
            for param in ['train_frac', 'run']:
                args.output_dir += '|'+param+':'+str(getattr(args, param))
    os.makedirs(args.output_dir, exist_ok=True)




if __name__ == "__main__":

    # Preliminary setup.
    args = parse_args()

    if args.pretrain_then_finetune:
        if args.model_type != 'strats':
            raise ValueError('--pretrain_then_finetune is only supported for STraTS.')
        if args.pretrain or args.pretrained_dir is not None or args.load_ckpt_path is not None:
            raise ValueError(
                '--pretrain_then_finetune cannot be combined with --pretrain, '
                '--pretrained_dir, or --load_ckpt_path.'
            )

        base_command = [
            sys.executable,
            os.path.abspath(__file__),
            *[argument for argument in sys.argv[1:] if argument != '--pretrain_then_finetune'],
        ]
        pretrain_overrides = []
        if args.pretrain_lr is not None:
            pretrain_overrides += ['--lr', str(args.pretrain_lr)]
        if args.pretrain_max_epochs is not None:
            pretrain_overrides += ['--max_epochs', str(args.pretrain_max_epochs)]
        subprocess.run(
            base_command + [
                '--pretrain', '1', '--output_dir_prefix', 'pretraining_',
                *pretrain_overrides,
            ],
            check=True,
        )
        subprocess.run(
            base_command + [
                '--pretrained_dir',
                os.path.join('..', 'outputs', args.dataset, 'pretraining_strats'),
                '--output_dir_prefix',
                'pretrained_',
            ],
            check=True,
        )
        raise SystemExit(0)
    
    if args.model_type == 'tcn':
        import os
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    
    set_output_dir(args)
    args.logger = Logger(args.output_dir, 'log.txt')
    args.logger.write('\n'+str(args))
    set_all_seeds(args.seed+int(args.run.split('o')[0]))

    if args.model_type == 'tcn':
        import torch
        import torch.backends.cudnn as cudnn
        torch.use_deterministic_algorithms(True, warn_only=False)
        cudnn.benchmark = False
        cudnn.deterministic = True
    

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available, but this training script expects a GPU.')
    if args.gpu_id < 0 or args.gpu_id >= torch.cuda.device_count():
        raise ValueError(f'Invalid --gpu_id {args.gpu_id}; found {torch.cuda.device_count()} CUDA device(s).')
    torch.cuda.set_device(args.gpu_id)
    args.device = torch.device(f'cuda:{args.gpu_id}')
    args.logger.write(f'\nUsing CUDA device: {args.device} ({torch.cuda.get_device_name(args.gpu_id)})')
    model_path_best = os.path.join(args.output_dir, 'checkpoint_best.bin')

    all_test = {'auroc': [], 'auprc': [], 'accuracy': [], 'minrp': [], 'f1': []}
    fold_training_runtimes = []
    fold_testing_runtimes = []
    fold_total_runtimes = []
    fold_completed_epochs = []
    fold_avg_training_epoch_seconds = []
    fold_avg_testing_epoch_seconds = []
    pooled_test_true, pooled_test_pred = [], []
    cv_runtime_start = time.perf_counter()

    for fold in range(1, 11):
        args.fold = fold
        if args.pretrained_dir is not None:
            args.load_ckpt_path = os.path.join(
                args.pretrained_dir, f'fold{fold}', 'checkpoint_best.bin'
            )
            if not os.path.exists(args.load_ckpt_path):
                raise FileNotFoundError(
                    f'Missing pretrained checkpoint for fold {fold}: {args.load_ckpt_path}'
                )
        # make a fold-specific output dir so logs/checkpoints don't collide
        args.output_dir = os.path.join(
            '../outputs', args.dataset,
            f'{args.output_dir_prefix}{args.model_type}', f'fold{fold}'
        )
        os.makedirs(args.output_dir, exist_ok=True)
        args.logger = Logger(args.output_dir, 'log.txt')
        args.logger.write(f"\n\n===== FOLD {fold} =====\n{args}\n")
        model_path_best = os.path.join(args.output_dir, 'checkpoint_best.bin')

        # load data
        dataset = PretrainDataset(args) if args.pretrain==1 else Dataset(args)

        # load model
        model_class = {'strats':Strats, 'istrats':Strats, 'gru':GRU_TS, 'tcn':TCN_TS,
                    'sand':SAND, 'grud':GRUD_TS, 'interpnet':InterpNet}
        model = model_class[args.model_type](args)
        model.to(args.device)
        count_parameters(args.logger, model)
        if args.load_ckpt_path is not None:
            curr_state_dict = model.state_dict()
            pt_state_dict = torch.load(args.load_ckpt_path, map_location=args.device)
            for k,v in pt_state_dict.items():
                if k in curr_state_dict and curr_state_dict[k].shape == v.shape:
                    curr_state_dict[k] = v
                elif k in curr_state_dict:
                    args.logger.write(
                        f'\nSkipping pretrained tensor {k}: '
                        f'{tuple(v.shape)} != {tuple(curr_state_dict[k].shape)}'
                    )
            model.load_state_dict(curr_state_dict)
            args.logger.write('\nLoaded pretrained STraTS weights from '+args.load_ckpt_path)

        # training loop
        fold_runtime_start = time.perf_counter()
        fold_testing_runtime_seconds = 0.0
        completed_epochs = 0
        num_train = len(dataset.splits['train'])
        num_batches_per_epoch = num_train/args.train_batch_size
        args.logger.write('\nNo. of training batches per epoch = '
                        +str(num_batches_per_epoch))
        args.max_steps = int(round(num_batches_per_epoch)*args.max_epochs)
        if args.validate_every is None:
            args.validate_every = int(np.ceil(num_batches_per_epoch))
        cum_train_loss, num_steps, num_batches_trained = 0,0,0
        wait, patience_reached = args.patience, False
        best_val_metric  = -np.inf
        best_val_res, best_test_res = None, None
        optimizer = AdamW(filter(lambda p:p.requires_grad, model.parameters()), lr=args.lr)
        train_bar = tqdm(range(args.max_steps))
        evaluator = PretrainEvaluator(args) if args.pretrain==1 else Evaluator(args)

        # results before any training
        if args.validate_after<0:
            results = evaluator.evaluate(model, dataset, 'val',  train_step=-1)
            if not(args.pretrain):
                evaluator.evaluate(model, dataset, 'eval_train', train_step=-1)
                evaluator.evaluate(model, dataset, 'test', train_step=-1)
        
        model.train()
        for step in train_bar:
            # load batch
            batch = dataset.get_batch()
            batch = {k:v.to(args.device) for k,v in batch.items()}

            # Reject non-finite dense-model batches.
            def _torch_assert_finite(name, x):
                if torch.isnan(x).any() or torch.isinf(x).any():
                    raise RuntimeError(f"{name} has NaN/Inf values!")

            if args.model_type in ['gru','tcn','sand']:
                _torch_assert_finite('batch.ts', batch['ts'])
                _torch_assert_finite('batch.demo', batch['demo'])
                _torch_assert_finite('batch.labels', batch['labels'])

            # forward pass
            loss = model(**batch)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("NaN/Inf loss encountered at step {}".format(step))

            # backward pass
            if not torch.isnan(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),0.3)
                if (step+1)%args.gradient_accumulation_steps==0:
                    optimizer.step()
                    optimizer.zero_grad()

            # add to cum loss
            cum_train_loss += loss.item()
            num_steps += 1
            num_batches_trained += 1

            # Log training losses.
            train_bar.set_description(str(np.round(cum_train_loss/num_batches_trained,5)))
            if (num_steps)%args.print_train_loss_every == 0:
                args.logger.write('\nTrain-loss at step '+str(num_steps)+': '
                                +str(cum_train_loss/num_batches_trained))
                cum_train_loss, num_batches_trained = 0, 0

            # run validatation
            if (num_steps>=args.validate_after) and (num_steps%args.validate_every==0):
                # get metrics on test and validation splits
                val_res = evaluator.evaluate(model, dataset, 'val', train_step=step)
                if not(args.pretrain):
                    evaluator.evaluate(model, dataset, 'eval_train', train_step=step)
                    test_eval_start = time.perf_counter()
                    test_res = evaluator.evaluate(model, dataset, 'test', train_step=step, return_outputs=True)
                    fold_testing_runtime_seconds += time.perf_counter() - test_eval_start
                else:
                    test_res = None
                completed_epochs += 1
                model.train(True)

                # Save ckpt if there is an improvement.
                curr_val_metric = val_res['loss_neg'] if args.pretrain \
                                    else val_res['auprc']+val_res['auroc']
                if curr_val_metric>best_val_metric:
                    best_val_metric = curr_val_metric
                    best_val_res, best_test_res = val_res, test_res
                    args.logger.write('\nSaving ckpt at ' + model_path_best)
                    torch.save(model.state_dict(), model_path_best)
                    wait = args.patience
                else:
                    wait -= 1
                    args.logger.write('Updating wait to '+str(wait))
                    if wait==0:
                        args.logger.write('Patience reached')
                        break

        fold_total_runtime_seconds = time.perf_counter() - fold_runtime_start
        fold_training_runtime_seconds = max(fold_total_runtime_seconds - fold_testing_runtime_seconds, 0.0)
        completed_epochs = max(completed_epochs, 1)
        avg_training_epoch_seconds = fold_training_runtime_seconds / completed_epochs
        avg_testing_epoch_seconds = fold_testing_runtime_seconds / completed_epochs

        fold_training_runtimes.append(fold_training_runtime_seconds)
        fold_testing_runtimes.append(fold_testing_runtime_seconds)
        fold_total_runtimes.append(fold_total_runtime_seconds)
        fold_completed_epochs.append(completed_epochs)
        fold_avg_training_epoch_seconds.append(avg_training_epoch_seconds)
        fold_avg_testing_epoch_seconds.append(avg_testing_epoch_seconds)

        args.logger.write(f"\nFold {fold} training runtime: {fold_training_runtime_seconds:.2f} seconds")
        args.logger.write(f"\nFold {fold} testing runtime: {fold_testing_runtime_seconds:.2f} seconds")
        args.logger.write(f"\nFold {fold} total runtime: {fold_total_runtime_seconds:.2f} seconds")
        args.logger.write(f"\nFold {fold} avg training time/epoch: {avg_training_epoch_seconds:.2f} seconds")
        args.logger.write(f"\nFold {fold} avg testing time/epoch: {avg_testing_epoch_seconds:.4f} seconds")

        if best_test_res is not None:
            args.logger.write(f"\nFold {fold} best test: {best_test_res}")
            for metric, val in best_test_res.items():
                if metric in all_test:
                    all_test[metric].append(val)
            if best_test_res.get('true') is not None and best_test_res.get('pred') is not None:
                pooled_test_true.append(best_test_res['true'])
                pooled_test_pred.append(best_test_res['pred'])
        else:
            args.logger.write(f"\nFold {fold} produced no test results.")
    

    #Results
    cv_runtime_seconds = time.perf_counter() - cv_runtime_start
    args.logger.write("\n\n=== 10‐fold summary ===")
    bootstrap_summary = None
    if pooled_test_true and pooled_test_pred:
        bootstrap_runtime_start = time.perf_counter()
        bootstrap_summary = bootstrap_confidence_intervals(
            evaluator,
            np.concatenate(pooled_test_true),
            np.concatenate(pooled_test_pred),
        )
        bootstrap_runtime_seconds = time.perf_counter() - bootstrap_runtime_start
        args.logger.write(
            f"\nPooled Bootstrap {int(BOOTSTRAP_ALPHA * 100)}% Confidence Intervals Across Held-Out Predictions:"
        )
    else:
        bootstrap_runtime_seconds = 0.0

    args.logger.write("\nRuntime Summary:")
    for run_index, (training_seconds, testing_seconds, total_seconds, avg_train_epoch, avg_test_epoch) in enumerate(
        zip(
            fold_training_runtimes,
            fold_testing_runtimes,
            fold_total_runtimes,
            fold_avg_training_epoch_seconds,
            fold_avg_testing_epoch_seconds,
        ),
        start=1,
    ):
        args.logger.write(f"\nFold {run_index} training: {training_seconds:.2f} seconds")
        args.logger.write(f"\nFold {run_index} testing: {testing_seconds:.2f} seconds")
        args.logger.write(f"\nFold {run_index} total: {total_seconds:.2f} seconds")
        args.logger.write(f"\nFold {run_index} avg training time/epoch: {avg_train_epoch:.2f} seconds")
        args.logger.write(f"\nFold {run_index} avg testing time/epoch: {avg_test_epoch:.4f} seconds")

    args.logger.write(
        f"\nMean avg training time/epoch across folds: {np.mean(fold_avg_training_epoch_seconds):.2f} seconds"
    )
    args.logger.write(
        f"\nMean avg testing time/epoch across folds: {np.mean(fold_avg_testing_epoch_seconds):.4f} seconds"
    )
    args.logger.write(f"\nTotal training runtime: {np.sum(fold_training_runtimes):.2f} seconds")
    args.logger.write(f"\nTotal testing runtime: {np.sum(fold_testing_runtimes):.2f} seconds")
    args.logger.write(f"\nTotal cross-validation runtime (excluding bootstrap): {cv_runtime_seconds:.2f} seconds")
    args.logger.write(f"\nBootstrap runtime: {bootstrap_runtime_seconds:.2f} seconds")

    for metric, vals in all_test.items():
        m, s = np.mean(vals), np.std(vals)
        if bootstrap_summary is None:
            args.logger.write(f"\n{metric:6s} : {m:.4f} ± {s:.4f}")
            continue
        ci = bootstrap_summary[metric]
        args.logger.write(
            f"\n{metric:6s} : {m:.4f} ± {s:.4f} "
            f"[95% CI: {ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]"
        )
