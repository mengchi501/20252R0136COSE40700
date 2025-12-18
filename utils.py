import torch
import numpy as np

from torch_geometric.utils import degree

import os
import math
from tqdm import tqdm

from src.parse_args import args

import pickle

def read_triplets(dir_path, entity2id, relation2id) -> np.ndarray:
    '''
    :param dir_path: directory path where the data resides 
    :param entity2id: dictionary for converting entity names into entity ids
    :param relation2id: dictionary for converting relation names into relation ids

    :returns: triple information with entity & relation ids
    '''
    triplets = []
    
    with open(dir_path) as f:
        for line in f:
            head, relation, tail = line.strip().split('\t')
            triplets.append((entity2id[head], relation2id[relation], entity2id[tail]))

    return np.array(triplets)

def load_data(dir_path):
    '''
    :param dir_path: directory path where the data resides 
    '''

    print("Data loaded from {}.".format(dir_path))

    # load entity id dictionary
    with open(os.path.join(dir_path, 'entities.dict')) as f:
        entity2id = dict()

        for line in f:
            eid, entity = line.strip().split('\t')
            entity2id[entity] = int(eid)

    # load relation id dictionary 
    with open(os.path.join(dir_path, 'relations.dict')) as f:
        relation2id = dict()

        for line in f:
            rid, relation = line.strip().split('\t')
            relation2id[relation] = int(rid)

    # read the raw triplets and convert it into triplets with id
    train_triplets = read_triplets(os.path.join(dir_path, 'train.txt'), entity2id, relation2id) # np.array
    valid_triplets = read_triplets(os.path.join(dir_path, 'valid.txt'), entity2id, relation2id)
    test_triplets = read_triplets(os.path.join(dir_path, 'test.txt'), entity2id, relation2id)
    all_triplets = np.concatenate((train_triplets, valid_triplets, test_triplets))

    num_entities = len(entity2id)
    num_relations = len(relation2id)

    print('num_entity: {}'.format(num_entities))
    print('num_relation: {}'.format(num_relations))
    print('num_train_triples: {}'.format(len(train_triplets)))
    print('num_valid_triples: {}'.format(len(valid_triplets)))
    print('num_test_triples: {}'.format(len(test_triplets)))

    return entity2id, relation2id, num_entities, num_relations, train_triplets, valid_triplets, test_triplets, all_triplets

def negative_sampling(pos_samples, negative_ratio, num_entities):
    '''
    Generates negative samples based on given positive samples \\
    Used during training

    :param pos_samples: positive samples which will be the basis of negative samples. train data is passed
    :param num_entities: number of entities 
    :param negative_ratio: number of negative samples per single positive sample 
    :param filtered: whether to generate negative samples under filtered setting or not 

    :returns samples: entire samples containing positive samples & negative samples 
    :returns labels: labels indicating whether each sample is positive or negative 
    '''
    head, rel, tail = pos_samples.transpose()
    
    existing_entities = np.arange(num_entities)

    pos_samples_size = len(pos_samples)
    num_to_generate = pos_samples_size * negative_ratio
    neg_samples = np.tile(pos_samples, (negative_ratio, 1))

    labels = np.zeros(pos_samples_size * (1 + negative_ratio), dtype=np.float32)
    labels[:pos_samples_size] = 1
    labels = torch.from_numpy(labels).to(args.gpu)

    values = np.random.choice(existing_entities, size=num_to_generate)

    head_tail = np.random.uniform(size=num_to_generate) # depending on this value, choose whether to corrupt head or tail 
    head = head_tail > 0.5
    tail = head_tail <= 0.5
    
    neg_samples[head, 0] = values[head]
    neg_samples[tail, 2] = values[tail]

    return np.concatenate((pos_samples, neg_samples)), labels

# Not used
def edge_normalization(edge_index, edge_type, num_entities, num_relations):
    src, dest = edge_index

    deg = degree(dest, num_entities, dtype=float)
    edge_norm = torch.Tensor([1 / deg[d] for d in dest])
    
    return edge_norm


def sample_random_triples(triples, sample_size):
    all_edges = np.arange(len(triples))
    indices = np.random.choice(all_edges, sample_size, replace=False)

    return triples[indices]

def construct_graph(triples, num_relations):
    '''
    Based on the given information, generate edge_index & edge_type which will be used during RGCN process 

    :param triples: graph will be constructed based on these triplets, i.e. train_triplets will be passed  \\
         the passed triples are converted into ids, (num_triplets, 3)
    :param num_relations: number of relations 
    :param negative_ratio: number of negative samples per single positive sample 

    :returns edge_index: source & dest information of each edges, (num_edges, 2), torch.Tensor
    :returns edge_type: relation type of each edges, (num_edges), torch.Tensor 
    :returns edge_norm: normalizing constant for each edge, used during convolution process 
    '''
    
    head, rel, tail = triples.transpose()
    head = torch.tensor(head, dtype=torch.long)
    rel = torch.tensor(rel, dtype=torch.long)
    tail = torch.tensor(tail, dtype=torch.long)

    # create bi-directional graph 
    if args.bidirectional:
        head, tail = torch.cat((head, tail)), torch.cat((tail, head))
        rel = torch.cat((rel, rel + num_relations))

    edge_index = torch.stack((head, tail)).to(int).to(args.gpu)
    edge_type = rel.to(int).to(args.gpu)

    return edge_index, edge_type

def calc_mrr(entity_embedding, relation_embedding, eval_triplets, decoder, hr2t_all, tr2h_all, hits=[], mode='valid'):
    '''
    test set에 포함돼있는 모든 triple들에 대한 rank를 계산하여 성능 측정 \\
    일단 filtering 안 하는 거로 진행 \\
    {s -(r)-> o} 와 {o -(r)-> s} 모두 측정 

    :param entity_embedding: RGCN model이 처리한 entity embeddings 
    :param relation_embedding: 학습한 relation embeddings 
    :param eval_tripltes: 성능 평가할 triplets
    :param all_triplets: train + valid + test triplets 

    returns result
    '''
    with torch.no_grad():
        res = dict()
        entity_mrr = {}

        eval_triplets = torch.from_numpy(eval_triplets).to(args.gpu)

        batch_top = args.batch_size
        batch_bot = 0

        for batch_bot in range(0, eval_triplets.shape[0], args.batch_size):
            batch_top = batch_bot + args.batch_size
            if batch_top >= eval_triplets.shape[0]:
                batch_top = eval_triplets.shape[0]
            if batch_bot == batch_top:
                break
            head = eval_triplets[batch_bot:batch_top, 0] # (num_edges)
            rel = eval_triplets[batch_bot:batch_top, 1] # (num_edges) 
            tail = eval_triplets[batch_bot:batch_top, 2] # (num_edges)

            head_emb = entity_embedding[head] # (batch_size, emb_dim)
            rel_emb = relation_embedding[rel]
            tail_emb = entity_embedding[tail]

            num_queries = len(head)
            rows = torch.arange(num_queries).to(int).to(args.gpu)

            ranks_tail, ranks_head = torch.tensor([]).to(args.gpu), torch.tensor([]).to(args.gpu)

            #=== predict tail based on head & relation ===#
            pred_tail = decoder.calc_score(head_emb, rel_emb, entity_embedding)

            target_pred_tail = pred_tail[rows, tail] # (num_queries) 

            for i in range(num_queries):
                labels_tail = hr2t_all[(head[i].item(), rel[i].item())].to(bool).to(args.gpu) # (num_entities), golden label들만 1로 표시 
                pred_tail[i] = torch.where(labels_tail.byte(), -torch.ones_like(pred_tail[i]).to(args.gpu) * 10000000, pred_tail[i]).to(args.gpu)
                pred_tail[i, tail[i]] = target_pred_tail[i]

            ranks_tail = 1 + torch.argsort(torch.argsort(pred_tail, dim=1, descending=True), dim=1, descending=False)[rows, tail]

            #=== predict head based on tail & relation ===#
            pred_head = decoder.calc_score(tail_emb, rel_emb, entity_embedding, 'head')

            target_pred_head = pred_head[rows, head]

            for i in range(num_queries):
                labels_head = tr2h_all[(tail[i].item(), rel[i].item())].to(bool).to(args.gpu)
                pred_head[i] = torch.where(labels_head.byte(), -torch.ones_like(pred_head[i]).to(args.gpu) * 10000000, pred_head[i]).to(args.gpu)
                pred_head[i, head[i]] = target_pred_head[i]

            ranks_head = 1 + torch.argsort(torch.argsort(pred_head, dim=1, descending=True), dim=1, descending=False)[rows, head]

            ranks = torch.concat([ranks_tail, ranks_head])

            ranks = ranks.float()
            res['count'] = torch.numel(ranks) + res.get('count', 0.0)
            res['mr'] = torch.sum(ranks).item() + res.get('mr', 0.0)
            res['mrr'] = torch.sum(1.0 / ranks).item() + res.get('mrr', 0.0)
            for k in hits:
                res['hits{}'.format(k)] = torch.numel(ranks[ranks <= (k)]) + res.get('hits{}'.format(k), 0.0)

            if mode == 'test':
                for idx in range(len(ranks_tail)):
                    h = head[idx]
                    t = tail[idx]
                    rank = ranks_tail[idx].cpu().item()
                    if h not in entity_mrr.keys():
                        entity_mrr[h] = []
                        entity_mrr[h].append(1 / rank)
                    if t not in entity_mrr.keys():
                        entity_mrr[t] = []
                        entity_mrr[t].append(1 / rank)
                for idx in range(len(ranks_head)):
                    h = head[idx]
                    t = tail[idx]
                    rank = ranks_head[idx].cpu().item()
                    if h not in entity_mrr.keys():
                        entity_mrr[h] = []
                        entity_mrr[h].append(1 / rank)
                    if t not in entity_mrr.keys():
                        entity_mrr[t] = []
                        entity_mrr[t].append(1 / rank)

        if mode == 'test':            
            res_entity_mrr = dict()

            for idx in entity_mrr.keys():
                mrr = sum(entity_mrr[idx]) / len(entity_mrr[idx])
                res_entity_mrr[idx] = mrr

            print(f'Saving per entity MRR')
            with open(os.path.join('/home/seungwon/MyRGCN/output/per_degree', 'per_entity_mrr_{}.pickle'.format(args.trial)), 'wb') as f:
                pickle.dump(res_entity_mrr, f)

        count = float(res['count'])
        # print(f'count of evaluation set: {count}')
        for key, val in res.items():
            res[key] = round(val / count, 6)
            # res[key] = val / count

        return res