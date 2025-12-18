import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn.conv import MessagePassing, RGCNConv, FastRGCNConv, GCNConv
from torch_geometric.utils import add_self_loops, degree

from src.parse_args import args
from src.model.decoder import TransE_Decoder

class TransE_Model(nn.Module):
    def __init__(self, args, num_entities, num_relations):
        super(TransE_Model, self).__init__()

        self.args = args

        self.entity_embedding = nn.Embedding(num_entities, args.emb_dim)
        self.relation_embedding = nn.Parameter(torch.Tensor(num_relations, args.emb_dim))

        self.decoder = TransE_Decoder()
        # nn.init.xavier_uniform_(self.relation_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding, gain=nn.init.calculate_gain('relu'))

    def get_score(self, x, triplets):
        '''
        :param x: processed entity embeddings
        :param triplets: triplets to be evaluated 
        '''
        return self.decoder(x, self.relation_embedding, triplets)

    def pred_loss(self, x, triplets, labels):
        '''
        :param x: processed entity embeddings
        :param triplets: positive samples + negative samples, (pos_samples_num + neg_sample_nums, 3)
        :param labels: indicates whether each triplet is positive or negative, (pos_samples_num + neg_samples_num) 

        :returns: Binary Cross-Entropy Loss 
        '''
        score = self.get_score(x, triplets)
        
        # if args.decoder.lower() == 'distmult':
        # return F.binary_cross_entropy_with_logits(score, labels)
        p_score = score[torch.where(labels>0)]
        n_score = score[torch.where(labels<=0)]
        y = torch.Tensor([-1]).to(args.gpu)
        loss_func = nn.MarginRankingLoss(margin=float(args.margin), reduction="sum")
        return loss_func(p_score, n_score, y) / len(triplets)
    
    def reg_loss(self, x):
        '''
        :param x: processed entity embeddings 
        '''
        return torch.abs(1.0 - torch.mean(x.pow(2)))
    
    def total_loss(self, x, triplets, labels):
        '''
        :param x: processed entity embeddings
        :param triplets: positive samples + negative samples, (pos_samples_num + neg_sample_nums, 3)
        :param labels: indicates whether each triplet is positive or negative, (pos_samples_num + neg_samples_num) 

        :returns: Total loss which will be used for optimization
        '''
        return self.pred_loss(x, triplets, labels) + args.penalty * self.reg_loss(x)