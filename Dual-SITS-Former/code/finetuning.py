import torch
from torch.utils.data import DataLoader
from model import BERT
from trainer import BERTFineTuner
from dataset import FinetuneDataset
import numpy as np
import random
import os
import argparse
import pickle as pkl
import json


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def Config():
    parser = argparse.ArgumentParser()
    # Required parameters
    parser.add_argument(
        "--dataset_path",
        default='/home/ubuntu/CDL_Crop',
        type=str,
        required=False,
        help="Path to the labeled dataset.",
    )
    parser.add_argument(
        "--train_dataset_path",
        default='/home/ubuntu/CDL_Crop/TRAIN',
        type=str,
        required=False,
        help="Path to the labeled dataset.",
    )
    parser.add_argument(
        "--pretrain_path",
        default="/home/ubuntu/SITS-Former-dual/sample_checkpoints/newpretrain2",
        type=str,
        required=False,
        help="The storage path of the pre-trained model parameters.",
    )
    parser.add_argument(
        "--finetune_path",
        default='/home/ubuntu/final_finetunes_0/dual_sf_3/finetune_0',
        type=str,
        required=False,
        help="The output directory where the fine-tuning checkpoints will be written.",
    )
    parser.add_argument(
        "--append_indices",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="",
    )
    parser.add_argument(
        "--with_cuda",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Whether cuda is available.",
    )
    parser.add_argument(
        "--cuda_devices",
        default=None,
        type=int,
        help="List of cuda devices.",
    )
    parser.add_argument(
        "--num_workers",
        default=4,
        type=int,
        help="Number of loader worker processes.",
    )
    parser.add_argument(
        "--max_length",
        default=50,
        type=int,
        help="The maximum length of input time series. Sequences longer "
        "than this will be truncated, sequences shorter will be padded.",
    )
    parser.add_argument(
        "--patch_size",
        default=5,
        type=int,
        help="Size of the input patches.",
    )
    parser.add_argument(
        "--num_features",
        default=10,
        type=int,
        help="The dimensionality of satellite observations.",
    )
    parser.add_argument(
        "--num_classes",
        default=9,
        type=int,
        help="Number of classes.",
    )
    parser.add_argument(
        "--hidden_size",
        default=256,
        type=int,
        help="Number of hidden neurons of the Transformer network.",
    )
    parser.add_argument(
        "--layers",
        default=3,
        type=int,
        help="Number of layers of the Transformer network.",
    )
    parser.add_argument(
        "--attn_heads",
        default=8,
        type=int,
        help="Number of attention heads of the Transformer network.",
    )
    parser.add_argument(
        "--learning_rate",
        default=1e-4,
        type=float,
        help="",
    )
    parser.add_argument(
        "--weight_decay",
        default=1e-4,
        type=float,
        help="",
    )
    parser.add_argument(
        "--epochs",
        default=100,
        type=int,
        help="",
    )
    parser.add_argument(
        "--batch_size",
        default=5,
        type=int,
        help="",
    )
    parser.add_argument(
        "--dropout",
        default=0.1,
        type=float,
        help="",
    )
    args = parser.parse_args()

    config_dict = vars(args)
    finetune_path = args.finetune_path
    os.makedirs(finetune_path, exist_ok=True)
    config_file_path = os.path.join(finetune_path, "config.json")

    with open(config_file_path, "w") as f:
        json.dump(config_dict, f, indent=4)
        
    return args


if __name__ == "__main__":
    setup_seed(0)
    config = Config()

    train_path = os.path.join(config.train_dataset_path)
    # valid_path = os.path.join(config.dataset_path, 'VALIDATE')
    test_path = os.path.join(config.dataset_path, 'TEST')

    print("Loading datasets...")
    train_dataset = FinetuneDataset(train_path, config.num_features, config.patch_size,
                                    config.max_length, append_indices=config.append_indices)
    # valid_dataset = FinetuneDataset(valid_path, config.num_features, config.patch_size,
    #                                 config.max_length, append_indices=config.append_indices)
    test_dataset = FinetuneDataset(test_path, config.num_features, config.patch_size,
                                   config.max_length, append_indices=config.append_indices)
    print("Training samples: %d, testing samples: %d" %
          (train_dataset.TS_num, test_dataset.TS_num))

    print("Creating dataloader...")
    train_data_loader = DataLoader(train_dataset, shuffle=True, num_workers=config.num_workers,
                                   batch_size=config.batch_size, drop_last=False)
    # valid_data_loader = DataLoader(valid_dataset, shuffle=False, num_workers=config.num_workers,
    #                                batch_size=config.batch_size, drop_last=False)
    test_data_loader = DataLoader(test_dataset, shuffle=False, num_workers=config.num_workers,
                                  batch_size=config.batch_size, drop_last=False)

    print("Initialing SITS-Former...")
    bert = BERT(num_features=config.num_features,
                hidden=config.hidden_size,
                n_layers=config.layers,
                attn_heads=config.attn_heads,
                dropout=config.dropout)
    if config.pretrain_path is not None:
        print("Loading pre-trained model parameters...")
        bert_path = os.path.join(config.pretrain_path, 'checkpoint.tar')
        if os.path.exists(bert_path):
            # Loading params properly
            checkpoint = torch.load(bert_path)
            state_dict = checkpoint # ["model_state_dict"]
            remove_keys = ["classification.linear.weight", "classification.linear.bias"]

            adjusted_state_dict = {}
            for key in state_dict.keys():
                if key in remove_keys:
                    continue
                new_key = key.replace('bert.', '')
                adjusted_state_dict[new_key] = state_dict[key]
            
            bert.load_state_dict(adjusted_state_dict, strict=False)
        else:
            print('Cannot find the pre-trained parameter file, please check the path!')
    # if config.pretrain_path is not None:
    #     print("Loading pre-trained model parameters...")
    #     print(config.pretrain_path)
    #     bert_path = os.path.join(config.pretrain_path, 'checkpoint.bert.tar')
    #     if os.path.exists(bert_path):
    #         bert.load_state_dict(torch.load(bert_path))
    #     else:
    #         print('Cannot find the pre-trained parameter file, please check the path!')

    print("Creating downstream task trainer...")
    trainer = BERTFineTuner(bert, config.num_classes,
                            train_loader=train_data_loader,
                            valid_loader=None,
                            lr=config.learning_rate,
                            weight_decay=config.weight_decay,
                            with_cuda=config.with_cuda,
                            cuda_devices=config.cuda_devices)

    print("Training/Fine-tuning SITS-Former...")
    # Best_OA = 0
    # Best_Kappa = 0
    # Best_F1 = 0
    mini_loss = np.Inf
    metrics = {"train_loss": []} #, "valid_F1score":[], "valid_kappa":[], "valid_loss": [], "valid_oa":[]}
    test_metrics = {"test_loss": [], "test_OA": [], "test_kappa": [], "test_F1score":[]}
    # train_losses = []
    # valid_F1scores = []
    for epoch in range(config.epochs):
        # train_loss, valid_loss, valid_oa, valid_kappa, valid_F1score = trainer.train(epoch)
        train_loss = trainer.train(epoch)
        metrics["train_loss"].append(train_loss)
        # metrics["valid_F1score"].append(valid_F1score)
        # metrics["valid_loss"].append(valid_loss)
        # metrics["valid_oa"].append(valid_oa.item())
        # metrics["valid_kappa"].append(valid_kappa)
        
        # if valid_F1score >= Best_F1:
        #     Best_OA = valid_oa
        #     Best_Kappa = valid_kappa
        #     Best_F1 = valid_F1score
        if mini_loss > train_loss:
            mini_loss = train_loss
            trainer.save(epoch, config.finetune_path)
       
        trainer.save(epoch, config.finetune_path, file_name="checkpoint_current.tar")
        # if (epoch+1)%10 == 0:
        #     print("\n")
        #     print("Testing SITS-Former...")
        #     trainer.load(config.finetune_path, file_name="checkpoint_current.tar")
        #     test_loss, test_OA, test_kappa, test_F1score, confusion_matrix, test_report = trainer.test(test_data_loader)
        #     test_metrics['test_loss'].append(test_loss)
        #     test_metrics['test_OA'].append(test_OA)
        #     test_metrics['test_kappa'].append(test_kappa)
        #     test_metrics['test_F1score'].append(test_F1score)
        #     print('Best performance on the test set: Test loss =%.2f%%, OA = %.2f%%, Kappa = %.4f,\
        #     medium_F1score = %.2f%%' %  (test_loss, test_OA, test_kappa, test_F1score))
        #     pkl.dump((test_loss, test_OA, test_kappa, test_F1score), open(os.path.join(config.finetune_path, f'test_metrics_{epoch}.pkl'), 'wb'))
        #     pkl.dump(confusion_matrix, open(os.path.join(config.finetune_path, f'conf_mat_{epoch}.pkl'), 'wb'))
        #     pkl.dump(test_report, open(os.path.join(config.finetune_path, f'test_report_{epoch}.pkl'), 'wb'))
        #     print(test_report)

    metrics_path = os.path.join(config.finetune_path, "metrics.json")

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # test_metrics_path = os.path.join(config.finetune_path, "test_metrics.json")

    # with open(test_metrics_path, "w") as f1:
    #     json.dump(test_metrics, f1, indent=4)

    print("\n")
    print("Testing SITS-Former...")
    #trainer.load(config.finetune_path)
    #test_loss, test_OA, test_kappa, test_F1score, confusion_matrix, test_report = trainer.test(test_data_loader)
    #print('Best performance on the test set: Test loss =%.2f%%, OA = %.2f%%, Kappa = %.4f, medium_F1score = %.2f%%' %
     #     (test_loss, test_OA, test_kappa, test_F1score))
    #pkl.dump((test_loss, test_OA, test_kappa, test_F1score), open(os.path.join(config.finetune_path, 'test_metrics.pkl'), 'wb'))

    #pkl.dump(confusion_matrix, open(os.path.join(config.finetune_path, 'conf_mat.pkl'), 'wb'))
    #pkl.dump(test_report, open(os.path.join(config.finetune_path, 'test_report.pkl'), 'wb'))
    #print(test_report)

    trainer.load(config.finetune_path, file_name='checkpoint_current.tar')
    test_loss_current, test_OA_current, test_kappa_current, test_F1score_current, confusion_matrix_current, test_report_current = trainer.test(test_data_loader)
    print('Best performance on the test set: Test loss =%.2f%%, OA = %.2f%%, Kappa = %.4f, medium_F1score = %.2f%%' %
          (test_loss_current, test_OA_current, test_kappa_current, test_F1score_current))
    pkl.dump((test_loss_current, test_OA_current, test_kappa_current, test_F1score_current), open(os.path.join(config.finetune_path, 'test_metrics_current.pkl'), 'wb'))

    pkl.dump(confusion_matrix_current, open(os.path.join(config.finetune_path, 'conf_mat_current.pkl'), 'wb'))
    pkl.dump(test_report_current, open(os.path.join(config.finetune_path, 'test_report_current.pkl'), 'wb'))
    print(test_report_current)
