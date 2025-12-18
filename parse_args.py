import argparse
import sys

def str2bool(v):
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def decoder_name(d):
    if d.lower() == 'distmult':
        return 'DistMult'
    if d.lower() == 'transe':
        return 'TransE'


parser = argparse.ArgumentParser(allow_abbrev=False)

# Encoder 
parser.add_argument('--num_layers', default=2, type=int, help='number of convolution layers')
parser.add_argument('--emb_dim', default=100, type=int, help='embedding dimension of entity & relations')
parser.add_argument('--block_dim', default=5, type=int, help='dimension of blocks used in block decomposition')
# parser.add_argument('--block_emb_dim', default=20, type=int, help='embedding dimension of each block')
parser.add_argument('--activ_func', default='relu', type=str, help='activation function')
parser.add_argument('--encoder', default='fastrgcn', type=str, help='type of GCN to use')

# GCN
parser.add_argument('--hid_dim', default=100, type=int, help='embedding dimension of hidden representation')

# Encoder regularization
parser.add_argument('--dropout_general', default=0.4, type=float, help='dropout rate for general edges')
parser.add_argument('--dropout_selfloop', default=0.2, type=float, help='dropout rate for self-loop edges')

# Decoder regularization 
parser.add_argument('--decoder', default='DistMult', type=decoder_name, help='decoder name')
parser.add_argument('--penalty', default=0.01, type=float, help='penalty for l2')

# TransE
parser.add_argument('--margin', default=8.0, help='the margin of MarginLoss used for TransE')

# Optimizer 
parser.add_argument('--optimizer_name', default='Adam', help='optimizer to use')
parser.add_argument('--lr', default=0.01, type=float, help='learning rate')

# Training 
parser.add_argument('--neg_ratio', default=1, type=int, help='how many negative samples to create per positive sample')
parser.add_argument('--filtered', default=True, type=bool, help='generate negative samples in filtered setting or not')
parser.add_argument('--epoch_num', default=10000, type=int, help='maximum number of epochs for training')
parser.add_argument('--evaluate_every', default=100, type=int, help='check validation for every specified epochs')
parser.add_argument('--patience', default=5, type=int, help='patience for early stopping')
parser.add_argument('--batch_size', default=512, type=int, help='batch size')

# Graph 
parser.add_argument('--bidirectional', default=True, type=str2bool, help='add inverse edges in order to make the graph bidirectional')
parser.add_argument('--split_ratio', default=0.5, type=float, help='ratio of sampling train data graph')

# General 
parser.add_argument('--gpu', default=0, type=int, help='select which gpu to use')
parser.add_argument('--dataset', default='FB15k-237', type=str, help='dataset name')
parser.add_argument('--log_path', default='/home/seungwon/MyRGCN/output/logs', type=str, help='path of directory where the logs will be saved at')
parser.add_argument('--save_path', default='/home/seungwon/MyRGCN/output/best_models', type=str, help='path of directory where best models will be saved at')
parser.add_argument('--trial', default=0, type=int, help='trial number to identify model')

args, _ = parser.parse_known_args()