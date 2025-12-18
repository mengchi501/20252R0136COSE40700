from src.utils import negative_sampling, calc_mrr, sample_random_triples, construct_graph

from tqdm import tqdm
# from torchviz import make_dot

from src.parse_args import args

import torch

import time

torch.autograd.set_detect_anomaly(True)

class Processor:
    def __init__(self, args, kg):
        self.args = args
        self.kg = kg

        train_edge_index, train_edge_type = self.kg.get_train_graph()
        self.train_edge_index = train_edge_index
        self.train_edge_type = train_edge_type

        eval_edge_index, eval_edge_type = self.kg.get_eval_graph()
        self.eval_edge_index = eval_edge_index
        self.eval_edge_type = eval_edge_type

    def process_epoch_train(self, model, optimizer):
        '''
        processes entire data iterating batches and returns the total loss for the entire data 

        :returns total_loss:
        '''
        model.train()

        start_time = time.time()

        triples, labels = negative_sampling(self.kg.train_triplets, self.args.neg_ratio, self.kg.num_entities)

        assert triples.shape[0] == labels.shape[0]

        # 추가 
        sample_size = int(self.kg.train_triplets.shape[0] * args.split_ratio)
        sample_triples = sample_random_triples(self.kg.train_triplets, sample_size)
        train_edge_index, train_edge_type = construct_graph(sample_triples, self.kg.num_relations)

        if 'gcn' in self.args.encoder.lower():
            x = model(train_edge_index, train_edge_type)
        else:
            x = model.entity_embedding.weight

        optimizer.zero_grad()
        
        loss = model.total_loss(x, triples, labels)
        loss.backward()

        optimizer.step()

        end_time = time.time()
        train_epoch_time = end_time - start_time

        return loss.item(), train_epoch_time
    
    def process_epoch_eval(self, model, mode='valid'):
        model.eval()

        print('Start evaluation')

        if mode == 'valid':
            if 'gcn' in self.args.encoder.lower():
                x = model(self.train_edge_index, self.train_edge_type)
            else:
                x = model.entity_embedding.weight
            

            res = calc_mrr(
                            entity_embedding=x, 
                            relation_embedding=model.relation_embedding, 
                            eval_triplets=self.kg.valid_triplets, 
                            hr2t_all=self.kg.hr2t_all, 
                            tr2h_all=self.kg.tr2h_all, 
                            decoder=model.decoder,
                            hits=[1,3,5,10],
                            mode=mode
                        )
            # res = calc_mrr(model.entity_embedding.weight, model.relation_embedding, self.kg.valid_triplets, self.kg.sr2o_all, hits=[1,3,5,10])
        elif mode == 'test':
            if 'gcn' in self.args.encoder.lower():
                x = model(self.train_edge_index, self.train_edge_type)
            else:
                x = model.entity_embedding.weight

            res = calc_mrr(
                            entity_embedding=x, 
                            relation_embedding=model.relation_embedding, 
                            eval_triplets=self.kg.test_triplets, 
                            hr2t_all=self.kg.hr2t_all, 
                            tr2h_all=self.kg.tr2h_all, 
                            decoder=model.decoder,
                            hits=[1,3,5,10],
                            mode=mode
                        )
            # res = calc_mrr(model.entity_embedding.weight, model.relation_embedding, self.kg.test_triplets, self.kg.sr2o_all, hits=[1,3,5,10])
        
        return res