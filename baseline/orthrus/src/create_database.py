from create_database import cadets_e5, cadets_e3, clearscope_e5, clearscope_e3, theia_e3, theia_e5
from config import *
from provnet_utils import *

def main(cfg):
    dataset = cfg.dataset.name
    if dataset == 'cadets_e3':
        cadets_e3.main(cfg)
    elif dataset == 'cadets_e5':
        cadets_e5.main(cfg)
    elif dataset == 'theia_e3':
        theia_e3.main(cfg)
    elif dataset == 'theia_e5':
        theia_e5.main(cfg)
    elif dataset == 'clearscope_e3':
        clearscope_e3.main(cfg)
    elif dataset == 'clearscope_e5':
        clearscope_e5.main(cfg)

if __name__ == '__main__':
    args, unknown_args = get_runtime_required_args(return_unknown_args=True)
    cfg = get_yml_cfg(args)
    main(cfg)