import torch
import numpy as np
from pprint import pprint

data = torch.load("../src/SLOWFAST_8x8_R50_RGB_MECCANO.pyth", map_location="cpu")

print(f"Tipo raíz: {type(data)}")
if isinstance(data, dict):
    print("\nClaves y tipos de objetos:")
    for k, v in data.items():
        print(f"- {k}: {type(v)}")
        if isinstance(v, np.ndarray):
            print(f"  shape: {v.shape}, dtype: {v.dtype}")
            print(f"  ejemplo: {v.flat[0] if v.size > 0 else 'vacío'}")
        elif isinstance(v, torch.Tensor):
            print(f"  shape: {v.shape}, dtype: {v.dtype}")
            print(f"  ejemplo: {v.flatten()[0].item() if v.numel() > 0 else 'vacío'}")
        elif isinstance(v, list) and len(v) > 0:
            print(f"  list[0] type: {type(v[0])}")
            print(f"  ejemplo: {v[0]}")
        elif isinstance(v, dict) and len(v) > 0:
            first_key = next(iter(v))
            print(f"  dict[0] key: {first_key}, value type: {type(v[first_key])}")
            print(f"  dict[0] value: {str(v[first_key])[:100]}")
        elif isinstance(v, str):
            print(f"  ejemplo: {v[:100]}")
        elif hasattr(v, 'items') and len(v) > 0:  # OrderedDict
            first_key = next(iter(v))
            print(f"  OrderedDict[0] key: {first_key}, value type: {type(v[first_key])}")
            print(f"  OrderedDict[0] value: {str(v[first_key])[:100]}")
else:
    pprint(data)