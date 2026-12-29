"""CLI options shared by the two 3DGS demos and the analytic 20 m trial."""
import argparse
import math
import re

def dimensions(text):
    m=re.fullmatch(r'([1-9]\d*)[xX×]([1-9]\d*)',text)
    if not m:raise argparse.ArgumentTypeError('请用 宽x高，例如 640x480')
    return tuple(map(int,m.groups()))

def add_tag_options(parser):
    parser.add_argument('--tag-cm',type=float,help='ArUco 黑框边长，厘米，默认 30；含白边为 1.5 倍')
    parser.add_argument('--rear',type=dimensions,metavar='WxH',help='后视 RGB-D 分辨率，例如 640x480，默认 320x240')

def settings(parser,args):
    if (args.tag_cm is not None or args.rear is not None) and getattr(args,'mode','tags')!='tags':
        parser.error('--tag-cm 和 --rear 仅适用于 tags 模式')
    if args.tag_cm is not None and (not math.isfinite(args.tag_cm) or args.tag_cm<=0):
        parser.error('黑框边长必须为正的有限数值')
    return dict(side_m=args.tag_cm/100 if args.tag_cm is not None else None,size=args.rear)
