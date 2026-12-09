"""The original upper actor with a live actor/critic parameter vector."""
POLICY='decplm-live-upper-weights-v1'


def function(layout):
    import jax.numpy as jp
    actor={r['name']:r for r in layout if r['name'].startswith('actor.')}
    def infer(observations,parameters):
        def value(name):
            r=actor[name]
            return parameters[r['start']:r['stop']].reshape(r['shape'])
        x=observations
        for index in (0,2,4):
            x=x@value(f'actor.{index}.weight').T+value(f'actor.{index}.bias')
            if index!=4:x=jp.where(x>=0,x,jp.expm1(jp.minimum(x,0.)))
        return (x,)
    return infer
