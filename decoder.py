import torch
import torch.nn as nn

from src.parse_args import args

class Decoder:
    def __init__(self):
        pass

    def __call__(self, entity_embedding, relation_embedding, triplets):
        '''
        given the entity embeddings, relation embeddings and triplets, calculate the score of each triplet \\
        used during training to calculate loss 
        
        :param entity_embedding: the embeddings of entities 
        :param relation_embedding: the embeddings of relations 
        :param triplets: the triplets to calculate the scores of

        :returns score:
        '''
        pass

    def calc_score(self, ent_emb, rel_emb, entity_embedding, pred='both'):
        '''
        calculate the similarity between the query embeddings and the tail embeddings \\
        used during evaluation to rank candidate entities for each query 

        :param ent_emb: the embeddings of entities, (num_queries, emb_dim)
        :param rel_emb: the embeddings of relations, (num_queries, emb_dim)
        :param entity_embedding: the embedding of candidate entities, (num_entities, emb_dim)

        :returns res: the score of every candidate entities for each queries 
        '''
        pass

class DistMult_Decoder(Decoder):
    def __init__(self):
        pass

    def __call__(self, entity_embedding, relation_embedding, triplets):
        h,r,t = triplets.transpose()

        device = entity_embedding.device
        h_idx = torch.as_tensor(h, dtype=torch.long, device=device)
        r_idx = torch.as_tensor(r, dtype=torch.long, device=device)
        t_idx = torch.as_tensor(t, dtype=torch.long, device=device)

        h_emb = entity_embedding[h_idx]  # (num_triplets, emb_dim)
        r_emb = relation_embedding[r_idx]  # (num_triplets, emb_dim)
        t_emb = entity_embedding[t_idx]  # (num_triplets, emb_dim)

        # Unnormalized score value 
        # For loss calculation, sigmoid will be applied in binary_cross_entropy_with_logits() afterwards 
        score = torch.sum(h_emb * r_emb * t_emb, dim=1)  # (num_triplets)

        return score
    
    def calc_score(self, ent_emb, rel_emb, cand_emb, pred='both'):
        query_emb = ent_emb * rel_emb
        query_emb = query_emb.unsqueeze(1) # (num_queries, 1, emb_dim)

        res = query_emb * cand_emb # (num_queries, num_entities, emb_dim)
        res = torch.sum(res, dim=-1).to(args.gpu) # (num_queries, num_entities)

        return res
    
class TransE_Decoder(Decoder):
    def __init__(self):
        pass

    def __call__(self, entity_embedding, relation_embedding, triplets):
        h,r,t = triplets.transpose()

        device = entity_embedding.device
        h_idx = torch.as_tensor(h, dtype=torch.long, device=device)
        r_idx = torch.as_tensor(r, dtype=torch.long, device=device)
        t_idx = torch.as_tensor(t, dtype=torch.long, device=device)

        h_emb = entity_embedding[h_idx]  # (num_triplets, emb_dim)
        r_emb = relation_embedding[r_idx]  # (num_triplets, emb_dim)
        t_emb = entity_embedding[t_idx]  # (num_triplets, emb_dim)

        h_emb = self.norm_ent(h_emb)
        r_emb = self.norm_rel(r_emb)
        t_emb = self.norm_ent(t_emb)

        score = args.margin - torch.norm(h_emb + r_emb - t_emb, 1, -1)

        return score

    def calc_score(self, ent_emb, rel_emb, cand_emb, pred='tail'):
        ent_emb = self.norm_ent(ent_emb) # (num_queries, emb_dim)
        rel_emb = self.norm_rel(rel_emb) # (num_queries, emb_dim)
        cand_emb = self.norm_ent(cand_emb) # (num_entities, emb_dim)

        if pred == 'tail':
            query_emb = ent_emb + rel_emb # (num_queries, emb_dim)
        elif pred == 'head':
            query_emb = ent_emb - rel_emb
        query_emb = query_emb.unsqueeze(1) # (num_queries, 1, emb_dim) 

        res = query_emb - cand_emb # (num_queries, num_entities, emb_dim)
        res = args.margin - torch.norm(res, 1, -1) # (num_queries, num_entities) 

        return res


    def norm_rel(self, r):
        return nn.functional.normalize(r, 2, -1)

    def norm_ent(self, e):
        return nn.functional.normalize(e, 2, -1)