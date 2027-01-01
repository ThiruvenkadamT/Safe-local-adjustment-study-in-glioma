"""BrainIAC on 3D volumes: fixed features with logistic regression, and FedAvg on its last three layers."""

from functools import partial

from main import run

from safeadjust.config import load_config
from safeadjust.federated import VolumeTrainer
from safeadjust.imaging import prepare_volume
from safeadjust.networks import VolumeNet, brainiac_weights
from safeadjust.runs import arguments

if __name__ == "__main__":
    parser = arguments(__doc__, "brainiac")
    parser.add_argument("--weights", help="path of BrainIAC.ckpt")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["pretrained"] and not args.weights:
        parser.error("--weights is needed. See data/README.md.")
    weights = brainiac_weights(cfg, args.weights)
    make_net = partial(lambda w, c, rate: VolumeNet(c, w, rate), weights)
    run(args, cfg, "brainiac", prepare_volume, VolumeTrainer, make_net, ["fedavg"])
