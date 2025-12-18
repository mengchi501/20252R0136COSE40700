import torch
import torch.nn as nn

import os
import sys
import time
import logging

from src.parse_args import args
from src.model.RGCN import RGCN
from src.model.TransE_Model import TransE_Model

from src.data_load.KnowledgeGraph import KnowledgeGraph
from src.model.model_process import Processor

torch.autograd.set_detect_anomaly(True)


class Hub():
    def __init__(self, args):
        self.args = args

        self.prepare()

        self.kg = KnowledgeGraph(args)

        if 'gcn' in self.args.encoder.lower():
            self.model = RGCN(args, self.kg.num_entities, self.kg.num_relations).to(args.gpu)
        elif self.args.encoder.lower() == 'transe':
            self.model = TransE_Model(args, self.kg.num_entities, self.kg.num_relations).to(args.gpu)
        
        if args.optimizer_name == 'Adam':
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        else:
            pass

        self.args.logger.info(self.args)

    def prepare(self):
        file_dir = os.path.dirname(os.path.abspath(__file__))
        args.dataset_path = os.path.join(file_dir, 'data', args.dataset)

        args.log_path = os.path.join(self.args.log_path, f'{self.args.encoder}_{self.args.decoder}')
        if not os.path.exists(args.log_path):
            os.mkdir(args.log_path)
        self.set_logger()

        args.save_path = os.path.join(self.args.save_path, f'{self.args.encoder}_{self.args.decoder}')
        if not os.path.exists(args.save_path):
            os.mkdir(args.save_path)

    def set_logger(self):
        logger = logging.getLogger()
        formatter = logging.Formatter('%(asctime)s %(levelname)-8s: %(message)s')
        console_formatter = logging.Formatter('%(asctime)-8s: %(message)s')
        logging_file_name = os.path.join(self.args.log_path, f'{args.trial}.log')
        file_handler = logging.FileHandler(logging_file_name)
        file_handler.setFormatter(formatter)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.formatter = console_formatter
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.setLevel(logging.INFO)
        self.args.logger = logger

    def train(self):
        self.args.logger.info('Start training.')

        self.processor = Processor(self.args, self.kg)

        self.best_valid = 0.0
        self.stop_epoch = 0

        train_time = 0.0

        for epoch in range(self.args.epoch_num):
            self.epoch = epoch

            loss, train_epoch_time = self.processor.process_epoch_train(self.model, self.optimizer)
            train_time += train_epoch_time

            # evaluate with validation set 
            if epoch > 0 and epoch % args.evaluate_every == 0:
                valid_res = self.processor.process_epoch_eval(self.model, 'valid')
                
                self.args.logger.info(f"\tepoch {epoch} ({train_time:.2f}s) - Train Loss: {loss}, Valid MRR: {valid_res['mrr']}, Valid Hits@1: {valid_res['hits1']}, Valid Hits@10: {valid_res['hits10']}")
                train_time = 0.0
                
                if self.best_valid < valid_res['mrr']:
                    self.best_valid = valid_res['mrr']
                    self.stop_epoch = max(0, self.stop_epoch - 5)

                    # save best model 
                    self.args.logger.info('\tSaving best model...')
                    torch.save({'state_dict': self.model.state_dict(), 'epoch': epoch}, os.path.join(args.save_path, f'best_mrr_model_{args.trial}.pth'))
                else:
                    self.stop_epoch += 1
                    if self.stop_epoch >= self.args.patience:
                        self.args.logger.info('Early stopping!!')
                        break
                

    def test(self):
        self.args.logger.info('Loading best model...')
        checkpoint = torch.load(os.path.join(args.save_path, f'best_mrr_model_{args.trial}.pth'))
        self.model.load_state_dict(checkpoint['state_dict'])

        self.args.logger.info('Start testing.')

        test_res = self.processor.process_epoch_eval(self.model, 'test')

        return test_res

    def full_process(self):
        self.train()
        test_res = self.test()

        self.args.logger.info(f"Test result - Test MRR: {test_res['mrr']}, Test Hits@1: {test_res['hits1']}, Test Hits@3: {test_res['hits3']}, Test Hits@5: {test_res['hits5']}, Test Hits@10: {test_res['hits10']}")

if __name__ == '__main__':
    hub = Hub(args)
    hub.full_process()