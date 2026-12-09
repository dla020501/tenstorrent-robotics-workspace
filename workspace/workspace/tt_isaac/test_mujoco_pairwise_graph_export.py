import ast
from tt_isaac.mujoco_pairwise_graph_export import transform


def graph(stride='[1, 1]',dtype='ttnn.DataType.FLOAT32',external=False,free_output=False):
    lines=['def _main(inputs):','    x = inputs[0]'];current='x'
    for i,half in enumerate((16,8,4,2,1)):
        lines.extend([f'    a{i} = ttnn.slice({current}, [0, 0], [4, {half}], {stride if i==0 else "[1, 1]"})',f'    b{i} = ttnn.slice({current}, [0, {half}], [4, {half*2}], [1, 1])',f'    ttnn.deallocate({current}, False)',f'    c{i} = ttnn.add(a{i}, b{i}, dtype={dtype})',f'    ttnn.deallocate(a{i}, False)',f'    ttnn.deallocate(b{i}, False)']);current=f'c{i}'
    if external:lines.append('    use(c0)')
    if free_output:lines.append('    ttnn.deallocate(c4, False)')
    lines.append('    return [c4]');return '\n'.join(lines)


def test_closed_tree_replaced_with_original_source_and_final_output():
    text,records=transform(graph());assert len(records)==1
    assert 'c4 = pairwise_reduce(x)' in text and 'ttnn.deallocate(x, False)' in text
    assert 'ttnn.slice' not in text and 'ttnn.add' not in text
    compile(text,'generated','exec')


def test_strided_tree_not_replaced():assert not transform(graph(stride='[1, 2]'))[1]
def test_non_fp32_tree_not_replaced():assert not transform(graph(dtype='ttnn.DataType.BFLOAT16'))[1]
def test_escaping_intermediate_not_replaced():assert not transform(graph(external=True))[1]
def test_freed_result_not_replaced():assert not transform(graph(free_output=True))[1]
