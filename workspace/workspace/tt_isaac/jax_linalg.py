"""FP32 array decompositions for physics solvers on the TT JAX backend.

No host callbacks or CPU solver calls are used by these functions. Registration
is opt-in and platform-specific so the CPU reference keeps its native routines.
"""


def pairwise_sum_rows(value):
    # TTNN 0.79's large rank-3 middle-axis slice/add reduction is unstable:
    # actual9618x54 task Jacobians can lose/duplicate individual summands.
    # Keep exactly the same reduction tree in flattened 2D column slices.
    return reduce_sum(value,(value.ndim-2,))


def cholesky(a):
    import jax.numpy as jnp
    n=a.shape[-1]
    if a.shape[-2]!=n or a.dtype!=jnp.float32:
        raise ValueError('Physics TT Cholesky requires square FP32 matrices')
    # Rank-one Schur updates, avoiding an unsupported linalg primitive or TF32 GEMM.
    residual=a
    columns=[]
    rows=jnp.arange(n)
    for column in range(n):
        diagonal=jnp.sqrt(residual[...,column:column+1,column:column+1].reshape(a.shape[:-2]))
        source=residual[..., :,column:column+1].reshape(a.shape[:-1])
        vector=jnp.where(rows>=column,source/diagonal[...,None],0)
        columns.append(vector)
        residual=residual-vector[..., :,None]*vector[...,None,:]
    return jnp.stack(columns,axis=-1)


def dot_general(a,b,dimension_numbers,preferred_element_type=None,**unused):
    """General dot using FP32 products/pairwise sums instead of TF32 matmul."""
    import math
    import jax.numpy as jnp
    (ac,bc),(ab,bb)=dimension_numbers
    af=[i for i in range(a.ndim) if i not in (*ac,*ab)]
    bf=[i for i in range(b.ndim) if i not in (*bc,*bb)]
    batch=tuple(a.shape[i] for i in ab)
    ashape=tuple(a.shape[i] for i in af);bshape=tuple(b.shape[i] for i in bf)
    size=math.prod(a.shape[i] for i in ac)
    if not af and not bf:
        # Large batches of 3D edge dot products need no free matrix axes.
        # Keeping unit free axes pads each scalar dot to an entire tile.
        left=jnp.transpose(a,(*ab,*ac)).reshape(batch+(size,))
        right=jnp.transpose(b,(*bb,*bc)).reshape(batch+(size,))
        result=reduce_sum(left*right,(len(batch),))
        return result.astype(preferred_element_type) if preferred_element_type is not None else result
    if size<=4 and (not af or not bf):
        # Batched matrix/vector geometry also needs no trailing unit matrix
        # axis. Unroll the short contraction, preserving the same sum tree.
        left=jnp.transpose(a,(*ab,*af,*ac)).reshape(batch+((math.prod(ashape),) if af else ())+(size,))
        right=jnp.transpose(b,(*bb,*bc,*bf)).reshape(batch+(size,)+((math.prod(bshape),) if bf else ()))
        terms=[]
        for i in range(size):
            if af:terms.append(left[...,i]*right[...,i,None])
            else:terms.append(left[...,i,None]*right[...,i,:])
        terms.extend([None]*((1<<(size-1).bit_length())-size))
        while len(terms)>1:
            half=len(terms)//2
            terms=[terms[i] if terms[i+half] is None else terms[i]+terms[i+half] for i in range(half)]
        result=terms[0].reshape(batch+ashape+bshape)
        return result.astype(preferred_element_type) if preferred_element_type is not None else result
    if not af or not bf:
        # In particular J @ qvel must never create [rows,54,1], whose
        # middle-axis reduction both pads each scalar to a tile and can fail.
        if af:
            left=jnp.transpose(a,(*ab,*af,*ac)).reshape(batch+(math.prod(ashape),size))
            right=jnp.transpose(b,(*bb,*bc)).reshape(batch+(1,size))
        else:
            left=jnp.transpose(a,(*ab,*ac)).reshape(batch+(1,size))
            right=jnp.transpose(b,(*bb,*bf,*bc)).reshape(batch+(math.prod(bshape),size))
        product=left*right
        result=reduce_sum(product,(product.ndim-1,)).reshape(batch+ashape+bshape)
        return result.astype(preferred_element_type) if preferred_element_type is not None else result
    a=jnp.transpose(a,(*ab,*af,*ac)).reshape(*batch,math.prod(ashape),size,1)
    b=jnp.transpose(b,(*bb,*bc,*bf)).reshape(*batch,1,size,math.prod(bshape))
    result=pairwise_sum_rows(a*b).reshape(batch+ashape+bshape)
    return result.astype(preferred_element_type) if preferred_element_type is not None else result


def reduce_sum(a,axes):
    import math
    import jax.numpy as jnp
    free=tuple(i for i in range(a.ndim) if i not in axes)
    shape=tuple(a.shape[i] for i in free)
    size=math.prod(a.shape[i] for i in axes)
    # Treat free coordinates as matrix rows, rather than independent batches
    # of (reduction_size, 1) tiles. The latter pads BOTH short dimensions to
    # 32 and made an actual robot contact reduction allocate 6.2 GB per slice.
    value=jnp.transpose(a,(*free,*axes)).reshape(math.prod(shape),size)
    padded=1<<(size-1).bit_length()
    value=jnp.pad(value,((0,0),(0,padded-size)))
    while value.shape[-1]>1:
        half=value.shape[-1]//2
        value=value[:,:half]+value[:,half:]
    return value[:,0].reshape(shape)


def gather_rows(a,indices,mode,fill_value):
    """FP32 row gather without a BF16-only embedding operation."""
    from jax import lax
    import jax.numpy as jnp
    shape=indices.shape[:-1]
    index=indices.reshape(shape)
    valid=(index>=0)&(index<a.shape[0])
    index=jnp.clip(index,0,a.shape[0]-1)
    mask=index[...,None]==jnp.arange(a.shape[0])
    product=jnp.where(mask.reshape(shape+(a.shape[0],)+(1,)*(a.ndim-1)),a.reshape((1,)*len(shape)+a.shape),jnp.zeros((),dtype=a.dtype))
    result=reduce_sum(product,(len(shape),))
    if mode==lax.GatherScatterMode.FILL_OR_DROP:
        result=jnp.where(valid.reshape(shape+(1,)*(a.ndim-1)),result,fill_value)
    return result


def gather_points(a,indices,dims,mode,fill_value):
    import math
    from jax import lax
    import jax.numpy as jnp
    selected=tuple(dims.start_index_map);batches=tuple(dims.operand_batching_dims)
    index_batches=tuple(dims.start_indices_batching_dims)
    other_indices=tuple(i for i in range(indices.ndim-1) if i not in index_batches)
    free=tuple(i for i in range(a.ndim) if i not in (*selected,*batches))
    bshape=tuple(a.shape[i] for i in batches)
    qshape=tuple(indices.shape[i] for i in other_indices)
    fshape=tuple(a.shape[i] for i in free)
    sizes=tuple(a.shape[i] for i in selected);n=math.prod(sizes)
    indices=jnp.transpose(indices,(*index_batches,*other_indices,indices.ndim-1))
    flat=jnp.zeros(bshape+qshape,dtype=indices.dtype);valid=jnp.ones(bshape+qshape,dtype=bool)
    for k,size in enumerate(sizes):
        part=indices[...,k];valid=valid&(part>=0)&(part<size)
        flat=flat*size+jnp.clip(part,0,size-1)
    mask=flat[...,None]==jnp.arange(n)
    # Keep the selected value as one flat feature vector during masking. Small
    # trailing windows such as (2,3) would otherwise each pad to a 32x32 tile,
    # turning a convex edge gather into a >38 GB intermediate on this model.
    feature_size=math.prod(fshape)
    value=jnp.transpose(a,(*batches,*selected,*free)).reshape(bshape+(1,)*len(qshape)+(n,feature_size))
    # Selection must preserve infinities used for unlimited joint/force ranges.
    # Multiplication by a zero mask would create NaNs from unselected infinities.
    product=jnp.where(mask.reshape(bshape+qshape+(n,1)),value,jnp.zeros((),dtype=a.dtype))
    result=reduce_sum(product,(len(bshape)+len(qshape),)).reshape(bshape+qshape+fshape)
    if mode==lax.GatherScatterMode.FILL_OR_DROP:
        result=jnp.where(valid.reshape(bshape+qshape+(1,)*len(fshape)),result,fill_value)
    canonical=(*index_batches,*other_indices)
    positions=[];index_position=0;window_position=0
    for output_axis in range(result.ndim):
        if output_axis in dims.offset_dims:
            positions.append(len(canonical)+window_position);window_position+=1
        else:
            positions.append(canonical.index(index_position));index_position+=1
    return jnp.transpose(result,positions)


def gather_windows(a,indices,dims,slice_sizes,mode,fill_value):
    """Point or full-axis windows, including retained singleton slice axes."""
    from jax import lax
    import jax.numpy as jnp
    selected=tuple(i for i in dims.start_index_map if slice_sizes[i]==1 and a.shape[i]!=1)
    batching=tuple(dims.operand_batching_dims)
    # A full-axis window always starts at zero after the gather's clamping.
    components=[indices[...,k:k+1] for k,i in enumerate(dims.start_index_map) if i in selected]
    if not components:
        raise ValueError('Gather with no nontrivial selected axis')
    index=jnp.concatenate(components,axis=-1)
    free=tuple(i for i in range(a.ndim) if i not in (*selected,*batching))
    prefix=indices.ndim-1
    canonical_dims=lax.GatherDimensionNumbers(offset_dims=tuple(range(prefix,prefix+len(free))),
                    collapsed_slice_dims=selected,start_index_map=selected,
                    operand_batching_dims=batching,start_indices_batching_dims=dims.start_indices_batching_dims)
    value=gather_points(a,index,canonical_dims,mode,fill_value)
    windows=tuple(i for i in range(a.ndim) if i not in (*dims.collapsed_slice_dims,*batching))
    value=value.reshape(indices.shape[:-1]+tuple(slice_sizes[i] for i in windows))
    permutation=[];qi=0;wi=0
    for axis in range(value.ndim):
        if axis in dims.offset_dims:permutation.append(prefix+wi);wi+=1
        else:permutation.append(qi);qi+=1
    return jnp.transpose(value,permutation)


def dynamic_point_slice(a,starts,slice_sizes):
    """Point/full windows selected on device, with primitive clamping semantics."""
    from jax import lax
    import jax.numpy as jnp
    selected=tuple(i for i,(n,s) in enumerate(zip(a.shape,slice_sizes)) if s==1 and n!=1)
    if not selected:return a
    free=tuple(i for i in range(a.ndim) if i not in selected)
    index=jnp.stack([jnp.clip(starts[i],0,a.shape[i]-1) for i in selected])
    dims=lax.GatherDimensionNumbers(offset_dims=tuple(range(len(free))),
                                   collapsed_slice_dims=selected,start_index_map=selected)
    result=gather_points(a,index,dims,lax.GatherScatterMode.CLIP,None)
    return result.reshape(slice_sizes)


def triangular_solve(a,b,*,left_side,lower,transpose_a,conjugate_a,unit_diagonal):
    import jax.numpy as jnp
    if jnp.issubdtype(a.dtype,jnp.complexfloating) or conjugate_a:
        raise ValueError('Physics TT triangular solve supports real inputs only')
    if transpose_a:
        a=jnp.swapaxes(a,-1,-2);lower=not lower
    if not left_side:
        answer=triangular_solve(jnp.swapaxes(a,-1,-2),jnp.swapaxes(b,-1,-2),
                                left_side=True,lower=not lower,transpose_a=False,
                                conjugate_a=False,unit_diagonal=unit_diagonal)
        return jnp.swapaxes(answer,-1,-2)
    n=a.shape[-1]
    answer=jnp.zeros_like(b)
    indices=range(n) if lower else range(n-1,-1,-1)
    for row in indices:
        source=a[...,row:row+1,:].reshape(a.shape[:-2]+(n,1))
        dot=pairwise_sum_rows(source*answer)
        current=b[...,row:row+1,:].reshape(b.shape[:-2]+(b.shape[-1],))-dot
        if not unit_diagonal:
            diagonal=a[...,row:row+1,row:row+1].reshape(a.shape[:-2]+(1,))
            current=current/diagonal
        answer=jnp.concatenate((answer[...,:row,:],current[...,None,:],answer[...,row+1:,:]),axis=-2)
    return answer


def scatter_add_points(a,indices,updates,axes,window_dims,mode,replace=False):
    import math
    from jax import lax
    import jax.numpy as jnp
    free=tuple(i for i in range(a.ndim) if i not in axes)
    batch=indices.shape[:-1]
    count=math.prod(batch)
    sizes=tuple(a.shape[i] for i in axes)
    full=math.prod(sizes)
    index=jnp.zeros(batch,dtype=indices.dtype);valid=jnp.ones(batch,dtype=bool)
    for k,size in enumerate(sizes):
        part=indices[...,k]
        valid=valid&(part>=0)&(part<size)
        part=jnp.clip(part,0,size-1)
        index=index*size+part
    # Update batch dimensions precede the unindexed operand window dimensions.
    batch_dims=tuple(i for i in range(updates.ndim) if i not in window_dims)
    values=jnp.transpose(updates,(*batch_dims,*window_dims)).reshape((count,)+tuple(a.shape[i] for i in free))
    mask=jnp.arange(full)[:,None]==index.reshape(1,count)
    if mode!=lax.GatherScatterMode.CLIP:mask=mask&valid.reshape(1,count)
    occupied=jnp.any(mask,axis=1)
    if replace:
        # Set with repeated destinations is defined here as the last update.
        order=jnp.arange(count)+1
        winner=jnp.max(jnp.where(mask,order[None,:],0),axis=1)
        mask=mask&(order[None,:]==winner[:,None])
    product=mask.astype(a.dtype).reshape((full,count)+(1,)*len(free))*values[None,...]
    addition=reduce_sum(product,(1,)).reshape(sizes+tuple(a.shape[i] for i in free))
    order=(*axes,*free)
    permutation=tuple(order.index(i) for i in range(a.ndim))
    addition=jnp.transpose(addition,permutation)
    if replace:
        written=occupied.reshape(sizes+(1,)*len(free))
        written=jnp.broadcast_to(written,sizes+tuple(a.shape[i] for i in free))
        return jnp.where(jnp.transpose(written,permutation),addition,a)
    return a+addition


def argreduce(a,axis,index_dtype,maximum=False):
    """Stable first-index argmin/max without a tuple-valued HLO reduction."""
    import jax.numpy as jnp
    value=jnp.moveaxis(a,axis,-1)
    n=value.shape[-1];size=1<<(n-1).bit_length()
    index=jnp.broadcast_to(jnp.arange(n,dtype=index_dtype),value.shape)
    pads=[(0,0)]*value.ndim;pads[-1]=(0,size-n)
    value=jnp.pad(value,pads,constant_values=-jnp.inf if maximum else jnp.inf)
    index=jnp.pad(index,pads,constant_values=n)
    while value.shape[-1]>1:
        half=value.shape[-1]//2
        left,right=value[...,:half],value[...,half:]
        li,ri=index[...,:half],index[...,half:]
        better=(right>left) if maximum else (right<left)
        # JAX chooses the first NaN, then the first equal extremum. Contiguous
        # halves alone do not preserve tie order after the first tree level.
        nan_right=jnp.isnan(right);nan_left=jnp.isnan(left)
        equal=(right==left)|(nan_right&nan_left)
        choose=(nan_right&~nan_left)|(~nan_left&better)|(equal&(ri<li))
        value=jnp.where(choose,right,left);index=jnp.where(choose,ri,li)
    return index[...,0]


def scatter_batched_points(a,indices,updates,dims,mode,replace=False):
    import math
    from jax import lax
    import jax.numpy as jnp
    axes=tuple(dims.scatter_dims_to_operand_dims)
    batches=tuple(dims.operand_batching_dims)
    index_batches=tuple(dims.scatter_indices_batching_dims)
    windows=tuple(dims.update_window_dims)
    query=tuple(i for i in range(indices.ndim-1) if i not in index_batches)
    free=tuple(i for i in range(a.ndim) if i not in (*axes,*batches))
    bshape=tuple(a.shape[i] for i in batches)
    qshape=tuple(indices.shape[i] for i in query)
    sizes=tuple(a.shape[i] for i in axes);full=math.prod(sizes);count=math.prod(qshape)
    index=jnp.transpose(indices,(*index_batches,*query,indices.ndim-1))
    flat=jnp.zeros(bshape+qshape,dtype=indices.dtype);valid=jnp.ones(bshape+qshape,dtype=bool)
    for k,size in enumerate(sizes):
        part=index[...,k];valid=valid&(part>=0)&(part<size)
        flat=flat*size+jnp.clip(part,0,size-1)
    udims=tuple(i for i in range(updates.ndim) if i not in windows)
    order=tuple(udims[i] for i in (*index_batches,*query))+windows
    values=jnp.transpose(updates,order).reshape(bshape+(count,)+tuple(a.shape[i] for i in free))
    mask=jnp.arange(full).reshape((1,)*len(bshape)+(full,1))==flat.reshape(bshape+(1,count))
    if mode!=lax.GatherScatterMode.CLIP:mask=mask&valid.reshape(bshape+(1,count))
    occupied=jnp.any(mask,axis=-1)
    if replace:
        order=jnp.arange(count)+1
        winner=jnp.max(jnp.where(mask,order,0),axis=-1)
        mask=mask&(order==winner[...,None])
    fshape=tuple(a.shape[i] for i in free)
    product=jnp.where(mask.reshape(bshape+(full,count)+(1,)*len(free)),
                     values.reshape(bshape+(1,count)+fshape),jnp.zeros((),dtype=a.dtype))
    addition=reduce_sum(product,(len(bshape)+1,)).reshape(bshape+sizes+fshape)
    order=(*batches,*axes,*free);permutation=tuple(order.index(i) for i in range(a.ndim))
    addition=jnp.transpose(addition,permutation)
    if replace:
        occupied=occupied.reshape(bshape+sizes+(1,)*len(free))
        occupied=jnp.broadcast_to(occupied,bshape+sizes+fshape)
        return jnp.where(jnp.transpose(occupied,permutation),addition,a)
    return a+addition


def boolean_reduce(a,axes,all_values=False):
    import math
    import jax.numpy as jnp
    # A TT native sum of 0/1 predicates gives a count, not the normalized 0/1
    # representation required by a JAX boolean result used in multiplication.
    count=reduce_sum(a.astype(jnp.float32),axes)
    return count==math.prod(a.shape[i] for i in axes) if all_values else count>0


def install_tt_lowerings():
    from jax import lax
    from jax._src.lax import linalg
    from jax.interpreters import mlir
    mlir.register_lowering(linalg.cholesky_p,mlir.lower_fun(cholesky,multiple_results=False),platform='tt')

    def lower_triangular(ctx,a,b,**kwargs):
        return mlir.lower_fun(lambda x,y:triangular_solve(x,y,**kwargs),multiple_results=False)(ctx,a,b)
    mlir.register_lowering(linalg.triangular_solve_p,lower_triangular,platform='tt')

    def lower_dot(ctx,a,b,**kwargs):
        return mlir.lower_fun(lambda x,y:dot_general(x,y,**kwargs),multiple_results=False)(ctx,a,b)
    mlir.register_lowering(lax.dot_general_p,lower_dot,platform='tt')

    def lower_sum(ctx,a,**kwargs):
        return mlir.lower_fun(lambda x:reduce_sum(x,**kwargs),multiple_results=False)(ctx,a)
    mlir.register_lowering(lax.reduce_sum_p,lower_sum,platform='tt')

    def lower_argreduce(ctx,a,*,axes,index_dtype,maximum=False):
        if len(axes)!=1:raise ValueError('Arg reduction requires a single axis')
        return mlir.lower_fun(lambda x:argreduce(x,axes[0],index_dtype,maximum),multiple_results=False)(ctx,a)
    mlir.register_lowering(lax.argmin_p,lower_argreduce,platform='tt')
    mlir.register_lowering(lax.argmax_p,lambda *args,**kw:lower_argreduce(*args,maximum=True,**kw),platform='tt')

    def lower_boolean(ctx,a,*,axes,all_values=False):
        return mlir.lower_fun(lambda x:boolean_reduce(x,axes,all_values),multiple_results=False)(ctx,a)
    mlir.register_lowering(lax.reduce_or_p,lower_boolean,platform='tt')
    mlir.register_lowering(lax.reduce_and_p,lambda *args,**kw:lower_boolean(*args,all_values=True,**kw),platform='tt')

    from jax._src.lax import slicing
    def lower_dynamic_slice(ctx,a,*starts,slice_sizes):
        shape=ctx.avals_in[0].shape
        if len(starts)==len(shape) and all(s==1 or s==n for n,s in zip(shape,slice_sizes)):
            return mlir.lower_fun(lambda x,*indices:dynamic_point_slice(x,indices,slice_sizes),multiple_results=False)(ctx,a,*starts)
        return slicing._dynamic_slice_lower(ctx,a,*starts,slice_sizes=slice_sizes)
    mlir.register_lowering(lax.dynamic_slice_p,lower_dynamic_slice,platform='tt')

    def lower_gather(ctx,a,indices,*,dimension_numbers,slice_sizes,mode,fill_value,**kwargs):
        dims=dimension_numbers
        aval,index_aval=ctx.avals_in
        selected=tuple(dims.start_index_map);batches=tuple(dims.operand_batching_dims)
        point_gather=(set(selected)==set(dims.collapsed_slice_dims)
                      and all(slice_sizes[i]==(1 if i in (*selected,*batches) else aval.shape[i]) for i in range(len(aval.shape))))
        if point_gather:
            return mlir.lower_fun(lambda x,i:gather_points(x,i,dims,mode,fill_value),multiple_results=False)(ctx,a,indices)
        point_windows=(all(s==1 or s==n for s,n in zip(slice_sizes,aval.shape))
                       and any(slice_sizes[i]==1 and aval.shape[i]!=1 for i in selected))
        if point_windows:
            return mlir.lower_fun(lambda x,i:gather_windows(x,i,dims,slice_sizes,mode,fill_value),multiple_results=False)(ctx,a,indices)
        return slicing._gather_lower(ctx,a,indices,dimension_numbers=dims,slice_sizes=slice_sizes,
                                     mode=mode,fill_value=fill_value,**kwargs)
    mlir.register_lowering(lax.gather_p,lower_gather,platform='tt')

    def lower_scatter(ctx,a,indices,updates,*,dimension_numbers,mode,replace=False,**kwargs):
        dims=dimension_numbers;aval,_,uval=ctx.avals_in
        axes=tuple(dims.scatter_dims_to_operand_dims)
        free=tuple(i for i in range(len(aval.shape)) if i not in axes)
        windows=tuple(dims.update_window_dims)
        points=(set(dims.inserted_window_dims)==set(axes) and not dims.operand_batching_dims
                and not dims.scatter_indices_batching_dims and len(free)==len(windows)
                and all(aval.shape[i]==uval.shape[j] for i,j in zip(free,windows)))
        if points:
            return mlir.lower_fun(lambda x,i,u:scatter_add_points(x,i,u,axes,windows,mode,replace),multiple_results=False)(ctx,a,indices,updates)
        batches=tuple(dims.operand_batching_dims)
        free=tuple(i for i in range(len(aval.shape)) if i not in (*axes,*batches))
        batched_points=(bool(batches) and set(dims.inserted_window_dims)==set(axes)
                        and len(free)==len(windows)
                        and all(aval.shape[i]==uval.shape[j] for i,j in zip(free,windows)))
        if batched_points:
            return mlir.lower_fun(lambda x,i,u:scatter_batched_points(x,i,u,dims,mode,replace),multiple_results=False)(ctx,a,indices,updates)
        return slicing._scatter_lower(ctx,a,indices,updates,dimension_numbers=dims,mode=mode,**kwargs)
    mlir.register_lowering(lax.scatter_add_p,lower_scatter,platform='tt')
    mlir.register_lowering(lax.scatter_p,lambda *args,**kwargs:lower_scatter(*args,replace=True,**kwargs),platform='tt')
