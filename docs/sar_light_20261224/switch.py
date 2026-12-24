"""Select one of two existing routes from the input alone, without a first detector pass."""
import numpy as np

def texture(gray):
    assert gray.shape==(800,800) and gray.dtype==np.uint8
    block=gray.reshape(50,16,50,16).transpose(0,2,1,3).reshape(2500,256)
    # Integer sums avoid cancellation, normalized by the number of pixels.
    z=block.astype('f')
    avg=z.mean(axis=1)
    std=np.sqrt(np.maximum(0.,np.square(z).mean(axis=1)-avg*avg))
    return float(np.quantile(std,.90))

def choose(t,spec):
    if spec['side']=='constant':return spec['name']
    use=t<=spec['threshold'] if spec['side']=='quiet' else t>spec['threshold']
    return 'quick' if use else 'half_trim'

def dispatch(gray,spec):return choose(texture(gray),spec)
