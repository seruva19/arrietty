import torch,torchaudio
import os,sys,json
from tqdm import tqdm

from generate_4rvq import Tango
import kaldiio
from kaldiio import WriteHelper
import torch
import subprocess
import time
import sys


def require_cli_args(argv, argument_names):
    if len(argv) < len(argument_names) + 1:
        usage = " ".join(f"<{name}>" for name in argument_names)
        raise SystemExit(f"Usage: {os.path.basename(argv[0])} {usage}")


def resolve_item_path(item_path, data_root):
    if os.path.exists(item_path):
        return item_path
    return os.path.join(data_root, item_path)

def get_gpu_memory():
    _output_to_list = lambda x: x.decode('ascii').split('\n')[:-1]

    ACCEPTABLE_AVAILABLE_MEMORY = 1024
    COMMAND = "nvidia-smi --query-gpu=memory.free --format=csv"
    memory_free_info = _output_to_list(subprocess.check_output(COMMAND.split()))[1:]
    memory_free_values = [int(x.split()[0]) for i, x in enumerate(memory_free_info)]
    return memory_free_values

if __name__ == "__main__":
    require_cli_args(sys.argv, ['json_path', 'outdir', 'ds', 'data_root'])
    # Define Model
    json_path = sys.argv[1]
    outdir = sys.argv[2]
    ds = int(sys.argv[3])
    data_root = sys.argv[4]
    
    gpu_idx = int(os.environ['CUDA_VISIBLE_DEVICES'])
    while True:
        free_mem = get_gpu_memory()
        free_mem = free_mem[gpu_idx]
        if(free_mem > 25_000):
            print("GPU memory {}, run matrix cal".format(free_mem))
            break
        else:
            print("GPU memory {}, sleep 1min".format(free_mem))
            time.sleep(60)
    
    mus_infos = []
    with open(json_path) as f:
        for line in f:
            item = json.loads(line)
            mus_infos.append(item)

    tango = Tango(model_path = './saved/model_4rvq/model_2_fixed.safetensors', rvq_num=4)
    
    
    # Feature extraction loop
    with WriteHelper('ark,scp:{}/token.ark,{}/token.scp'.format(outdir, outdir), write_function="pickle") as writer:
        print('ark,scp:{}/token.ark,{}/token.scp'.format(outdir, outdir))
        bar = torch.zeros(4, 16384)
        for item_idx, item in tqdm(enumerate(mus_infos)):
            try:
                idx = item['idx']
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    codes = tango.file2code_ds(
                        resolve_item_path(item['path'], data_root), ds
                    )
                codes = codes.cpu()
                writer(str(idx), codes)
                for i0 in range(codes.shape[-1]):
                    bar[0, codes[0, 0, i0]] += 1
                    bar[1, codes[0, 1, i0]] += 1
                    bar[2, codes[0, 2, i0]] += 1
                    bar[3, codes[0, 3, i0]] += 1
            except Exception as e:
                print(item['path'])
                continue

            if(item_idx % 1000 == 0):
                print("=========")
                print(1 - (bar[0]==0).sum() / bar.shape[-1])
                print("=========")

