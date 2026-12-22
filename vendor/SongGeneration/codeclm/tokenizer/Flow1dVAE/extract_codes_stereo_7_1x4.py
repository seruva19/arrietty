import torch,torchaudio
import os,sys,json
from tqdm import tqdm

from generate_4rvq import Tango
import kaldiio
from kaldiio import WriteHelper


def require_cli_args(argv, argument_names):
    if len(argv) < len(argument_names) + 1:
        usage = " ".join(f"<{name}>" for name in argument_names)
        raise SystemExit(f"Usage: {os.path.basename(argv[0])} {usage}")


def resolve_item_path(item_path, data_root):
    if os.path.exists(item_path):
        return item_path
    return os.path.join(data_root, item_path)

if __name__ == "__main__":
    require_cli_args(sys.argv, ['json_path', 'outdir', 'data_root'])
    # Define Model
    json_path = sys.argv[1]
    outdir = sys.argv[2]
    data_root = sys.argv[3]
    
    mus_infos = []
    with open(json_path) as f:
        for line in f:
            item = json.loads(line)
            mus_infos.append(item)

    tango = Tango(model_path = './saved/model_4rvq/model_2_fixed.safetensors', rvq_num=4)
    
    
    # Feature extraction loop
    with WriteHelper('ark,scp:{}/token.ark,{}/token.scp'.format(outdir, outdir), write_function="pickle") as writer:
        print('ark,scp:{}/token.ark,{}/token.scp'.format(outdir, outdir))
        for item in tqdm(mus_infos):
            try:
                idx = item['idx']
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    codes = tango.file2code(resolve_item_path(item['path'], data_root))
                writer(str(idx), codes.cpu())
            except:
                print(item['path'])
                continue
