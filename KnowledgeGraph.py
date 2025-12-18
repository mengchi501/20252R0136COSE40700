import torch

import numpy as np

from src.utils import load_data, construct_graph

class KnowledgeGraph():
    def __init__(self, args):
        self.args = args

        entity2id, relation2id, num_entities, num_relations, train_triplets, valid_triplets, test_triplets, all_triplets = load_data(self.args.dataset_path)

        self.entity2id = entity2id
        self.relation2id = relation2id
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.train_triplets = train_triplets
        self.valid_triplets = valid_triplets
        self.test_triplets = test_triplets
        self.all_triplets = all_triplets

        self.hr2t_all = dict()
        self.tr2h_all = dict()
        self.expand_kg()

    def expand_kg(self):
        def add_key2val(dict, key, val):
            '''add {key: value} to dict'''
            if key not in dict.keys():
                dict[key] = set()
            dict[key].add(val)

        def filter_golden_label(label):
            y = np.zeros([self.num_entities], dtype=np.float32)
            for l in label:
                y[l] = 1.0
            return torch.FloatTensor(y)

        for (h, r, t) in self.all_triplets:
            add_key2val(self.hr2t_all, (h, r), t)
            add_key2val(self.tr2h_all, (t, r), h)
        
        for key, val in self.hr2t_all.items():
            self.hr2t_all[key] = filter_golden_label(val)
        
        for key, val in self.tr2h_all.items():
            self.tr2h_all[key] = filter_golden_label(val)

    def get_train_graph(self):
        train_edge_index, train_edge_type = construct_graph(self.train_triplets, self.num_relations)

        return train_edge_index, train_edge_type
    
    def get_eval_graph(self):
        eval_triplets = np.concatenate([self.valid_triplets, self.test_triplets])
        eval_edge_index, eval_edge_type = construct_graph(eval_triplets, self.num_relations)

        return eval_edge_index, eval_edge_type