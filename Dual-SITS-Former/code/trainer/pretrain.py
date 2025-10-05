from tqdm import tqdm
import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from model import BERT, BERTPrediction, BERTClassification
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score


torch.manual_seed(0)


class BERTTrainer:

    def __init__(self, bert: BERT, num_features: int, num_classes: int,
                 train_loader: DataLoader, valid_loader: DataLoader,
                 lr: float = 1e-3, warmup_epochs: int = 10, decay_gamma: float = 0.99,
                 gradient_clipping_value=5.0, w0=0.2, w1= 0.8,
                 with_cuda: bool = True, cuda_devices=None):

        cuda_condition = torch.cuda.is_available() and with_cuda
        self.device = torch.device("cuda" if cuda_condition else "cpu")

        self.bert = bert
        self.prediction_model = BERTPrediction(bert, num_features).to(self.device)
        self.classification_model = BERTClassification(bert, num_classes).to(self.device)

        self.train_loader = train_loader
        self.valid_loader = valid_loader

        self.optim = Adam(list(self.prediction_model.parameters()) +
                          list(self.classification_model.parameters()), lr=lr)
        self.warmup_epochs = warmup_epochs
        self.lr = lr
        self.optim_schedule = lr_scheduler.ExponentialLR(self.optim, gamma=decay_gamma)
        # self.optim_schedule = lr_scheduler.StepLR(self.optim, step_size=10, gamma=decay_gamma)
        # self.optim_schedule = LambdaLR(self.optim, lr_lambda=self.custom_lr_schedule)

        self.gradient_clipping = gradient_clipping_value

        self.prediction_loss_fn = nn.MSELoss(reduction='none')
        self.classification_loss_fn = nn.CrossEntropyLoss()

        self.w0 = w0  # (weight_prediction_loss, weight_classification_loss)
        self.w1 = w1
        if with_cuda and torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                print("Using %d GPUs for model pre-training" % torch.cuda.device_count())
                self.prediction_model = nn.DataParallel(self.prediction_model, device_ids=cuda_devices)
                self.classification_model = nn.DataParallel(self.classification_model, device_ids=cuda_devices)
            self.prediction_model = self.prediction_model.cuda()
            self.classification_model = self.classification_model.cuda()
            self.prediction_loss_fn = self.prediction_loss_fn.cuda()
            self.classification_loss_fn = self.classification_loss_fn.cuda()
            torch.backends.cudnn.benchmark = True

        self.writer = SummaryWriter()
         
    def custom_lr_schedule(self, epoch):
        # print(f"------------------------from custom lr--------------- {epoch} ")
        lr_max = self.lr
        warmup_epochs = self.warmup_epochs
        gamma1 = 0.95  # Decay factor for epochs 10–50
        gamma2 = 0.96  # Decay factor for epochs > 50
    
        if epoch < warmup_epochs:
            # Linear warm-up
            return 1 #(lr_max / warmup_epochs) * (epoch + 1)
        elif epoch <= 50:
            # Decay phase 1
            return (gamma1 ** (epoch - warmup_epochs))
        else:
            # Decay phase 2
            return (gamma1 ** (50 - warmup_epochs)) * (gamma2 ** (epoch - 50))

    def train(self, epoch):
        self.prediction_model.train()
        self.classification_model.train()

        data_iter = tqdm(enumerate(self.train_loader),
                         desc="EP_%s:%d" % ("train", epoch),
                         total=len(self.train_loader),
                         bar_format="{l_bar}{r_bar}")

        train_loss = 0.0
        train_classification_loss = 0.0
        train_prediction_loss = 0.0
        for i, data in data_iter:
            data = {key: value.to(self.device) for key, value in data.items()}

            # Forward pass
            prediction_output = self.prediction_model(data["bert_input"].float(),
                                                      data["timestamp"].long(),
                                                      data["bert_mask"].long())

            classification_output = self.classification_model(data["bert_input"].float(),
                                                              data["timestamp"].long(),
                                                              data["bert_mask"].long())

            # Compute losses
            prediction_loss = self.prediction_loss_fn(prediction_output, data["bert_target"].float())
            mask = data["loss_mask"].unsqueeze(-1)
            prediction_loss = (prediction_loss * mask.float()).sum() / mask.sum()

            classification_loss = self.classification_loss_fn(classification_output, data["class_label"].squeeze().long())

            # w1 = classification_loss/prediction_loss
            # Weighted sum of losses
            total_loss = self.w0 * classification_loss + self.w1 * prediction_loss

            # Backward pass
            self.optim.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(list(self.prediction_model.parameters()) +
                                      list(self.classification_model.parameters()),
                                      self.gradient_clipping)
            self.optim.step()

            train_loss += total_loss.item()
            post_fix = {
                "epoch": epoch,
                "iter": i,
                "avg_loss": train_loss / (i + 1),
                "total_loss": total_loss.item(),
                "prediction_loss": prediction_loss.item(),
                "classification_loss": classification_loss.item()
            }

            if i % 10 == 0:
                data_iter.write(str(post_fix))
                
        train_classification_loss = classification_loss / len(data_iter)
        train_prediction_loss = prediction_loss / len(data_iter)
        
        train_loss = train_loss / len(data_iter)
        
        current_lr = self.optim.param_groups[0]['lr']
        # print(f"epoch: {epoch} ; LR : {current_lr}")
        self.writer.add_scalar('Learning Rate', current_lr, global_step=epoch)


        self.writer.add_scalar('train_loss', train_loss, global_step=epoch)
        self.writer.add_scalar('train_classification_loss', train_classification_loss, global_step=epoch)
        self.writer.add_scalar('train_prediction_loss', train_prediction_loss, global_step=epoch)

        valid_loss, valid_classification_loss, valid_prediction_loss, valid_accuracy, valid_f1, valid_kappa = self.validate()
        self.writer.add_scalar('validation_loss', valid_loss, global_step=epoch)
        self.writer.add_scalar('valid_classification_loss', valid_classification_loss, global_step=epoch)
        self.writer.add_scalar('valid_prediction_loss', valid_prediction_loss, global_step=epoch)
        self.writer.add_scalar('validation_accuracy', valid_accuracy, global_step=epoch)
        self.writer.add_scalar('validation_f1', valid_f1, global_step=epoch)
        self.writer.add_scalar('validation_kappa', valid_kappa, global_step=epoch)

        
        if epoch >= self.warmup_epochs:
            self.optim_schedule.step()
        # self.optim_schedule.step()
        self.writer.add_scalar('cosine_lr_decay', self.optim_schedule.get_lr()[0], global_step=epoch)

        print("EP%d, train_loss=%.5f, validate_loss=%.5f" % (epoch, train_loss, valid_loss))
        return train_loss, train_classification_loss.item(), train_prediction_loss.item(), valid_loss, valid_classification_loss, valid_prediction_loss, valid_accuracy, valid_f1, valid_kappa 
  
    def validate(self):
        self.prediction_model.eval()
        self.classification_model.eval()

        valid_loss = 0.0
        valid_classification_loss = 0.0
        valid_prediction_loss = 0.0
        counter = 0
        all_preds = []
        all_labels = []
        for data in self.valid_loader:
            data = {key: value.to(self.device) for key, value in data.items()}

            with torch.no_grad():
                prediction_output = self.prediction_model(data["bert_input"].float(),
                                                          data["timestamp"].long(),
                                                          data["bert_mask"].long())

                classification_output = self.classification_model(data["bert_input"].float(),
                                                                  data["timestamp"].long(),
                                                                  data["bert_mask"].long())

                prediction_loss = self.prediction_loss_fn(prediction_output, data["bert_target"].float())
                mask = data["loss_mask"].unsqueeze(-1)
                prediction_loss = (prediction_loss * mask.float()).sum() / mask.sum()

                classification_loss = self.classification_loss_fn(classification_output, 
                                                                  data["class_label"].squeeze().long())
                # w1 = classification_loss/prediction_loss
                total_loss = self.w0 * classification_loss + self.w1 * prediction_loss


                valid_loss += total_loss.item()
                valid_classification_loss += classification_loss.item()
                valid_prediction_loss += prediction_loss.item()
                counter += 1

                # Save predictions and true labels for evaluation metrics
                preds = torch.argmax(classification_output, dim=1).cpu().numpy()
                labels = data["class_label"].squeeze().cpu().numpy()
    
                all_preds.extend(preds)
                all_labels.extend(labels)

        valid_loss /= counter
        valid_classification_loss /=counter
        valid_prediction_loss /=counter
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        kappa = cohen_kappa_score(all_labels, all_preds)

        # print(f"Validation Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}, Cohen's Kappa: {kappa:.4f}")

        return valid_loss, valid_classification_loss, valid_prediction_loss, accuracy, f1, kappa

    def save(self, epoch, path):
        if not os.path.exists(path):
            os.makedirs(path)

        output_path = os.path.join(path, "checkpoint.tar")
        torch.save({
            "prediction_model_state_dict": self.prediction_model.state_dict(),
            "classification_model_state_dict": self.classification_model.state_dict(),
            "optimizer_state_dict": self.optim.state_dict(),
            "epoch": epoch
        }, output_path)

        bert_path = os.path.join(path, "checkpoint.bert.tar")
        torch.save(self.bert.state_dict(), bert_path)
        self.bert.to(self.device)

        print("EP:%d Model Saved on:" % epoch, output_path)
        return output_path

    def load(self, path):
        input_path = os.path.join(path, "checkpoint.tar")

        try:
            checkpoint = torch.load(input_path, map_location=torch.device('cpu'))
            self.prediction_model.load_state_dict(checkpoint["prediction_model_state_dict"])
            self.classification_model.load_state_dict(checkpoint["classification_model_state_dict"])
            self.optim.load_state_dict(checkpoint["optimizer_state_dict"])
            self.prediction_model.train()
            self.classification_model.train()

            print("Model loaded from:" % input_path)
            return input_path
        except IOError:
            print("Error: parameter file does not exist!")
