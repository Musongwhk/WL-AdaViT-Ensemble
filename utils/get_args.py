import argparse


def parse_args():
    parser = argparse.ArgumentParser('FAIR Universe')

    parser.add_argument('--phase', type=str, default='train', help='train/ val / test')
    parser.add_argument("--data_dir", type=str, help="Directory where your data is stored")

    ## training
    parser.add_argument('--lr', type=float, default=2e-4, help='learning rate')
    parser.add_argument('--epochs', type=int, default=10, help='maximum epochs')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='optimizer weight decay')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size')
    parser.add_argument('--optimizer', type=str, default='Adam', help='optimizer type, select from Adam, AdamW')
    parser.add_argument('--scheduler', type=str, default='ReduceLROnPlateau',
                        help='learning rate scheduler, select from [CosineAnnealingLR, ReduceLROnPlateau]')

    ## data
    parser.add_argument('--fun_dim', type=int, default=1, help='input observation dimension')
    parser.add_argument('--out_dim', type=int, default=4, help='output observation dimension')

    ## models
    parser.add_argument('--model', type=str, default='Resnet18', help='model name')
    parser.add_argument('--dim', type=int, default=256, help='hidden dim')
    parser.add_argument('--depth', type=int, default=8, help='layers')
    parser.add_argument('--heads', type=int, default=8, help='number of heads')
    parser.add_argument('--mlp_dim', type=int, default=512, help='number of hidden units')
    parser.add_argument('--dim_head', type=int, default=32, help='number of hidden units')
    parser.add_argument('--act', type=str, default='gelu')
    parser.add_argument("--traditional_f_pos", type=str, default="",help="逗号分隔的特征索引，比如 '0,2,3,4'")

    args = parser.parse_args()
    return args