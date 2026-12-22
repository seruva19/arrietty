import torch,torchaudio
import os,sys,json
from tqdm import tqdm

from generate_septoken import Tango
import kaldiio
from kaldiio import WriteHelper
from audio import AudioFile


def require_cli_args(argv, argument_names):
    if len(argv) < len(argument_names) + 1:
        usage = " ".join(f"<{name}>" for name in argument_names)
        raise SystemExit(f"Usage: {os.path.basename(argv[0])} {usage}")


def resolve_item_path(item_path, data_root):
    if os.path.exists(item_path):
        return item_path
    return os.path.join(data_root, item_path)

def read_wav(fname, sample_rate=48_000):
    try:
        orig_samples, fs = torchaudio.load(fname)
    except:
        af = AudioFile(fname)
        orig_samples = af.read()
        fs = af.samplerate()
        orig_samples = orig_samples[0]
    if(fs!=sample_rate):
        orig_samples = torchaudio.functional.resample(orig_samples, fs, sample_rate)
        fs = sample_rate
    if orig_samples.shape[0] == 1:
        orig_samples = torch.cat([orig_samples, orig_samples], 0)
    return orig_samples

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

    tango = Tango(model_path="./saved/model_septoken/model_2.safetensors")
    
    
    # Feature extraction loop
    first_time = True
    with WriteHelper('ark,scp:{}/token_vocal.ark,{}/token_vocal.scp'.format(outdir, outdir), write_function="pickle") as writer_vocal,  WriteHelper('ark,scp:{}/token_bgm.ark,{}/token_bgm.scp'.format(outdir, outdir), write_function="pickle") as writer_bgm:
        print('ark,scp:{}/token_vocal.ark,{}/token_vocal.scp'.format(outdir, outdir))
        print('ark,scp:{}/token_bgm.ark,{}/token_bgm.scp'.format(outdir, outdir))
        for item in tqdm(mus_infos):
            try:
                idx = item['idx']
                full_path = resolve_item_path(item['path'], data_root)
                vocal_path = resolve_item_path(item['vocal_path'], data_root)
                bgm_paths = [
                    resolve_item_path(path, data_root) for path in item['bgm_path']
                ]
                vocal_tensor = read_wav(vocal_path)
                bgm_tensor = sum([read_wav(p) for p in bgm_paths])
                codes_vocal, codes_bgm = tango.sound2code(vocal_tensor, bgm_tensor)
                writer_vocal(str(idx), codes_vocal.cpu())
                writer_bgm(str(idx), codes_bgm.cpu())
                if(first_time):
                    first_time = False
                    print(codes_vocal.shape, codes_bgm.shape)
            except:
                print(item['vocal_path'])
                print(item['bgm_path'])
                continue
            

