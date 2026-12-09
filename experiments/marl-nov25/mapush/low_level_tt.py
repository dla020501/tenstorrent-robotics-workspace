"""Place the released Go1 locomotion, adaptation and actuator linear maps on the same TT chip."""
from torch import nn
from tt_backend import TTLinear

def place_linears(script, backend):
    layers=[]
    for name,layer in script.named_children():
        if layer.original_name == "Linear":
            output_size,input_size=layer.weight.shape
            linear=nn.Linear(input_size,output_size)
            linear.weight=nn.Parameter(layer.weight.detach(),requires_grad=False)
            linear.bias=nn.Parameter(layer.bias.detach(),requires_grad=False)
            layers.append(TTLinear(linear,backend))
        else:
            layers.append(layer)   # exact original scripted ELU / actuator activation on CPU
    return nn.Sequential(*layers).eval()

def port_locomotion(env, backend):
    env.adapt=place_linears(env.adapt,backend)
    env.body=place_linears(env.body,backend)
    env.actuator=place_linears(env.actuator,backend)
