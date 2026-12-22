import torch
import pickle
from scipy.spatial import distance


def numpy_to_tensor(arr, use_gpu=True, device='cuda:0'):
  if use_gpu:
    return torch.tensor(arr).to(device).float()
  else:
    return torch.tensor(arr).float()

def tensor_to_numpy(tensor):
  return tensor.cpu().detach().numpy()

class _PlainDataUnpickler(pickle.Unpickler):
  def find_class(self, module, name):
    raise pickle.UnpicklingError('global {}.{} is not allowed'.format(module, name))

  def persistent_load(self, pid):
    raise pickle.UnpicklingError('persistent pickle references are not allowed')


def _validate_plain(value, depth=0):
  if depth > 32:
    raise ValueError('pickle container nesting is too deep')
  if value is None or isinstance(value, (bool, int, float, str, bytes)):
    return
  if isinstance(value, dict):
    for key, item in value.items():
      _validate_plain(key, depth + 1)
      _validate_plain(item, depth + 1)
    return
  if isinstance(value, (list, tuple, set, frozenset)):
    for item in value:
      _validate_plain(item, depth + 1)
    return
  raise ValueError('pickle contains unsupported value type: {}'.format(type(value).__name__))


def pickle_load(f):
  with open(f, 'rb') as handle:
    value = _PlainDataUnpickler(handle).load()
    if handle.read(1):
      raise pickle.UnpicklingError('trailing pickle data is not allowed')
  _validate_plain(value)
  return value

def pickle_dump(obj, f):
  pickle.dump(obj, open(f, 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
