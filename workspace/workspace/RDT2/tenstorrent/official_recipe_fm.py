"""BF16 expert parameters for the pinned official DeepSpeed recipe.

Uses the existing native instruction graph with BF16 residuals and gains.
The paired CPU model uses a true batch64; this device executes batch-one
samples and reduces their gradients before a single global-batch update.
"""
import ttnn
import ttml
from ttml.common.utils import no_grad
from tenstorrent.autocast_fm import AutocastFMExpert
from tenstorrent.ttml_fm import TTMLFMExpert
from tenstorrent.ttml_ops import FlowMix, FlowTarget


class OfficialBF16MSE(ttml.autograd.Function):
    @staticmethod
    def forward(ctx,prediction,target):
        a,b=[v.get_value(ttml.autograd.PreferredPrecision.NATIVE) for v in (prediction,target)]
        assert a.dtype==b.dtype==ttnn.bfloat16
        ctx.save_for_backward(a,b)
        difference=ttnn.subtract(a,b,fast_and_approximate_mode=False)
        squared=ttnn.multiply(difference,difference,fast_and_approximate_mode=False)
        return ttnn.mean(ttnn.typecast(squared,ttnn.float32),dim=[2,3],keepdim=True)

    @staticmethod
    def backward(ctx,dy):
        a,b=ctx.saved_tensors
        difference=ttnn.subtract(a,b,fast_and_approximate_mode=False)
        norm=ttnn.typecast(ttnn.multiply(ttnn.typecast(dy,ttnn.float32),2/(24*20)),ttnn.bfloat16)
        return ttnn.multiply(difference,norm,fast_and_approximate_mode=False),None


class OfficialRecipeFMExpert(AutocastFMExpert):
    def __init__(self,config,checkpoint):
        TTMLFMExpert.__init__(self,config,checkpoint,dtype=ttnn.bfloat16)
        self.autocast_plans={}

    def loss(self,state,actions,noise,timestep,cache,cross_mask):
        noisy=FlowMix.apply(actions,noise,timestep)
        prediction=self.predict_velocity(state,noisy,timestep,cache,cross_mask)
        target=FlowTarget.apply(actions,noise)
        return OfficialBF16MSE.apply(prediction,target)

    def predict_action(self,state,noise,cache,cross_mask):
        device=state.get_value(ttml.autograd.PreferredPrecision.NATIVE).device()
        time=ttnn.zeros((1,1,1,1),dtype=ttnn.bfloat16,layout=ttnn.TILE_LAYOUT,device=device)
        value=noise.get_value(ttml.autograd.PreferredPrecision.NATIVE)
        assert value.dtype==ttnn.bfloat16
        steps=self.config['noise_scheduler']['num_inference_timesteps']
        with no_grad():
            for _ in range(steps):
                prediction=self.predict_velocity(state,ttml.autograd.create_tensor(value,False),time,cache,cross_mask)
                delta=ttnn.typecast(ttnn.multiply(ttnn.typecast(prediction.get_value(ttml.autograd.PreferredPrecision.NATIVE),ttnn.float32),1/steps),ttnn.bfloat16)
                value=ttnn.add(value,delta,fast_and_approximate_mode=False)
                time=ttnn.add(time,1/steps,fast_and_approximate_mode=False)
        return ttml.autograd.create_tensor(value,False)
