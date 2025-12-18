import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn.conv import MessagePassing, RGCNConv, FastRGCNConv, GCNConv
from torch_geometric.utils import add_self_loops, degree

from src.parse_args import args
from src.model.decoder import DistMult_Decoder, TransE_Decoder

import math

torch.autograd.set_detect_anomaly(True)

class RGCN(nn.Module):
    def __init__(self, args, num_entities, num_relations):
        super(RGCN, self).__init__()
        self.args = args

        self.entity_embedding = nn.Embedding(num_entities, args.emb_dim)
        self.relation_embedding = nn.Parameter(torch.Tensor(num_relations, args.emb_dim))

        
        # nn.init.xavier_uniform_(self.relation_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding, gain=nn.init.calculate_gain('relu'))

        if self.args.bidirectional:
            num_relations *= 2

        print(f'num_relations for RGCNConv: {num_relations}')

        if args.encoder.lower() == 'fastrgcn':
            self.conv1 = FastRGCNConv(in_channels=args.emb_dim, 
                                out_channels=args.emb_dim, 
                                num_relations=num_relations,
                                num_blocks=args.block_dim)
            self.conv2 = FastRGCNConv(in_channels=args.emb_dim, 
                                out_channels=args.emb_dim, 
                                num_relations=num_relations,
                                num_blocks=args.block_dim)
        elif args.encoder.lower() == 'rgcn':
            self.conv1 = RGCNConv(in_channels=args.emb_dim, 
                              out_channels=args.emb_dim, 
                              num_relations=num_relations,
                              num_blocks=args.block_dim)
            self.conv2 = RGCNConv(in_channels=args.emb_dim, 
                                out_channels=args.emb_dim, 
                                num_relations=num_relations,
                                num_blocks=args.block_dim)
        elif args.encoder.lower() == 'gcn':
            self.conv1 = GCNConv(in_channels=args.emb_dim, 
                              out_channels=args.hid_dim, 
                              add_self_loops=True
                              )
            self.conv2 = GCNConv(in_channels=args.hid_dim, 
                                out_channels=args.emb_dim, 
                                add_self_loops=True
                                )
        else:
            pass

        if args.activ_func == 'relu':
            self.activ_func = F.relu
        else:
            self.activ_func = F.relu

        if args.decoder.lower() == 'distmult':
            print(f'\tuse DistMult_Decoder as decoder.')
            self.decoder = DistMult_Decoder()
        elif args.decoder.lower() == 'transe':
            print(f'\tuse TransE_Decoder as decoder.')
            self.decoder = TransE_Decoder()
        else:
            self.decoder = DistMult_Decoder()

        print('Model created.')

    def forward(self, edge_index, edge_type):
        '''
        :param entity: entity indices
        :param edge_index: information of edges, contains 2 lists with the index of the source node & destination node respectively, (2, num_edges) 
        :param edge_type: the type of relations each edges have, (num_edges)
        :param edge_norm: normalizing constants of each edges, (num_edges)

        :returns score:
        '''

        x = self.entity_embedding.weight

        if args.encoder.lower() == 'gcn':
            x = self.conv1(edge_index=edge_index, 
                        x=x)
        else:
            x = self.conv1(edge_index=edge_index,
                        edge_type=edge_type, 
                        x=x)
        x = self.activ_func(x)
        x = F.dropout(x, p=args.dropout_general, training=self.training)
        if args.encoder.lower() == 'gcn':
            x = self.conv2(edge_index=edge_index, 
                        x=x)
        else:
            x = self.conv2(edge_index=edge_index,
                        edge_type=edge_type, 
                        x=x)
        
        return x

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
        return F.binary_cross_entropy_with_logits(score, labels)
        # elif args.decoder.lower() == 'transe':
        #     p_score = score[torch.where(labels>0)]
        #     n_score = score[torch.where(labels<=0)]
        #     y = torch.Tensor([-1]).to(args.gpu)
        #     loss_func = nn.MarginRankingLoss(margin=float(args.margin), reduction="sum")
        #     return loss_func(p_score, n_score, y) / len(triplets)
    
    def reg_loss(self, x):
        '''
        :param x: processed entity embeddings 
        '''
        return torch.mean(x.pow(2)) + torch.mean(self.relation_embedding.pow(2))
    
    def total_loss(self, x, triplets, labels):
        '''
        :param x: processed entity embeddings
        :param triplets: positive samples + negative samples, (pos_samples_num + neg_sample_nums, 3)
        :param labels: indicates whether each triplet is positive or negative, (pos_samples_num + neg_samples_num) 

        :returns: Total loss which will be used for optimization
        '''
        return self.pred_loss(x, triplets, labels) + args.penalty * self.reg_loss(x)