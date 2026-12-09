"""Add Korean explanations while preserving measured outputs and the live model sources."""
import ast
import hashlib
import json
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter


def main():
    repo = Path('/workspace/workspace/RDT2')
    target = repo / 'notebooks/qwen_npu_annotated_ko'
    annotations = {
        'tenstorrent/official_recipe_conditioner.py': [
            ('class OfficialRecipeQwenConditioner(TTMLQwenConditioner):',
             '# 상위 클래스는 TTML로 vision·language 가중치를 장치에 올리고 NPU 모듈을 구성합니다.\n'),
            ('        text,vision=prepare_official_metadata(self.config,raw)',
             '        # CPU: 원시 토큰에서 위치·패딩·RoPE 표 등 비학습 메타데이터를 만듭니다.\n'),
            ("        vision_inputs=self.vision.prepare_inputs(raw['pixel_values'].bfloat16(),vision)",
             '        # CPU에서 영상 dtype/입력 형식을 준비하고, TTML/TTNN 장치 텐서로 업로드합니다.\n'),
            ('        features=self.vision.forward(*vision_inputs)',
             '        # NPU: vision transformer의 학습된 영상 특징을 실제로 계산합니다.\n'),
            ('        embedded=self.language.embed(tokens,features,image_metadata)',
             '        # NPU: 임베딩을 계산하고 영상 토큰 자리에 NPU 영상 특징을 배치합니다.\n'),
            ('        hidden,cache=self.language.forward(embedded,rotations,mask,return_cache)',
             '        # NPU: Qwen decoder를 실행합니다. 반환 cache의 K/V가 오차 비교 대상입니다.\n'),
        ],
        'tenstorrent/ttml_qwen_language.py': [
            ('import torch\n', '# Torch는 가중치와 위치/토큰 메타데이터의 호스트 처리에 사용됩니다.\n'),
            ('import ttnn\n', '# 실제 신경망 연산은 Tenstorrent TTNN 및 TTML 장치 텐서로 수행합니다.\n'),
            ('class TextRoPE(ttml.autograd.Function):',
             '# torch.autograd.Function이 아닙니다. TTML의 사용자 정의 미분 연산입니다.\n'),
            ('        first = ttnn.multiply(value,cos,fast_and_approximate_mode=False)',
             '        # NPU에서 q*cos와 rotate_half(q)*sin을 각각 계산해 더합니다.\n'),
            ('    def linear(self,x,prefix):',
             '    # prefix로 q_proj/k_proj/v_proj 등의 체크포인트 가중치를 선택합니다.\n'),
            ("        return DirectLinear.apply(x,self.parameters[prefix+'.weight'],bias,self.gain_programs)",
             '        # BF16 경로: TTML DirectLinear → sfpu_linear.linear → TTNN C++ 커널입니다.\n'),
            ('    def prepare_inputs(self,metadata):',
             '    # 토큰·마스크·회전 표를 준비하고 Tensor.from_numpy/from_torch로 장치에 올립니다.\n'),
            ('    def block(self,x,unused_mask,layer,rotations,mask,return_cache=True,pack_cache=False):',
             '    # 아래 x는 Torch 텐서가 아니라 TTML 장치 텐서입니다. 덧셈도 TTML 연산입니다.\n'),
            ("        q = VisionHeads.apply(self.linear(norm,prefix+'.self_attn.q_proj'),28)",
             '        # 같은 정규화 입력에 서로 다른 Wq/Wk/Wv를 곱합니다. Q는 28개, K/V는 4개 head입니다.\n'),
            ('        q,k = [TextRoPE.apply(value,*rotations) for value in [q,k]]',
             '        # Q와 K에만 RoPE를 적용합니다. V는 v_proj와 head 분리 이후 값 그대로입니다.\n'),
            ('        attended = VisionSDPA.apply(',
             '        # NPU: QKᵀ → 마스크/softmax → 확률과 V의 곱으로 attention 출력을 만듭니다.\n'),
            ("        gate,up=self.linear(norm,prefix+'.mlp.gate_proj'),self.linear(norm,prefix+'.mlp.up_proj')",
             '        # NPU: 두 MLP projection, SwiGLU, down projection, residual 덧셈을 이어서 실행합니다.\n'),
        ],
        'tenstorrent/ttml_linear.py': [
            ('class DirectLinear(ttml.autograd.Function):',
             '# Q/K/V projection에서 실제로 사용하는 TTML 연산입니다. PyTorch/XLA 컴파일 경로가 아닙니다.\n'),
            ('        value, matrix = [tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE) for tensor in (x,weight)]',
             '        # TTML 래퍼에서 TTNN 장치 텐서를 꺼냅니다. CPU로 복사하지 않습니다.\n'),
            ('        ctx.save_for_backward(value,matrix)',
             '        # TTML이 학습 시 역전파에 사용할 장치 입력/가중치를 보관합니다.\n'),
            ('        return native_linear(value,matrix,vector)',
             '        # sfpu_linear.py의 linear 함수가 직접 C++ device kernel을 실행합니다. y=xWᵀ+b입니다.\n'),
            ('        dx = native_linear(dy,ttnn.transpose(weight,-1,-2)) if ctx.requires[0] else None',
             '        # 학습 경로: 필요한 경우에만 입력/가중치 gradient도 같은 NPU 커널로 계산합니다.\n'),
        ],
        'tenstorrent/sfpu_linear.py': [
            ('def linear(x, weight, bias=None):',
             '# x, weight, bias는 이미 Tenstorrent 장치에 올라간 TTNN 텐서입니다.\n'),
            ('    device = x.device()', '    # 텐서가 속한 실제 장치에 출력 버퍼와 커널을 배치합니다.\n'),
            ('    coordinates = [ttnn.CoreCoord(',
             '    # 출력 계산을 Tensix 코어들에 분배합니다. CPU thread 분배가 아닙니다.\n'),
            ('    output = ttnn.empty(', '    # NPU DRAM에 TILE 형식의 출력 텐서를 할당합니다.\n'),
            ('    common = [tensor.buffer_address() for tensor in tensors]',
             '    # device kernel에 넘기는 주소는 각 NPU 텐서의 장치 버퍼 주소입니다.\n'),
            ('    config.fp32_dest_acc_en = True',
             '    # BF16 입력/출력을 사용해도 커널의 중간 합계는 FP32로 유지하도록 설정합니다.\n'),
            ("    root = Path(__file__).parent / 'kernels'",
             '    # 직접 작성된 TT-Metal C++ reader/compute/writer 커널의 소스 경로입니다.\n'),
            ('    kernels = [ttnn.KernelDescriptor(',
             '    # reader: 데이터 공급, compute: SFPU 곱/합, writer: 결과 저장을 지정합니다.\n'),
            ('    cbs = [ttnn.CBDescriptor(',
             '    # 코어 내부 circular buffer는 reader/compute/writer 사이의 데이터를 전달합니다.\n'),
            ('    ttnn.generic_op(',
             '    # TTNN이 이 TT-Metal 프로그램을 컴파일/캐시하고 NPU에서 실행합니다.\n'
             '    # 여기서 컴파일하는 것은 위 C++ device kernel이며, Torch 그래프의 XLA 변환이 아닙니다.\n'),
        ],
        'tenstorrent/kernels/sfpu_linear_compute.cpp': [
            ('void kernel_main() {', '// Tensix compute 코어에서 실행되는 실제 TT-Metal C++ 진입점입니다.\n'),
            ('    CircularBuffer a(0), b(1), bias(2), output(3), accumulator(4);',
             '    // reader가 공급한 입력/가중치와 출력/FP32 부분합에 대응하는 코어 내부 버퍼입니다.\n'),
            ('    for (uint32_t task = get_arg_val<uint32_t>(0);',
             '    // 호스트에서 분배한 출력 조각을 각 코어가 나눠 계산합니다.\n'),
            ('                    mul_binary_tile(1, 2, k == 0 ? 0 : 1);',
             '                    // SFPU에서 입력과 가중치를 곱합니다. 다음 add가 부분 곱을 누적합니다.\n'),
            ('                sfpu_reduce_init<PoolType::SUM, DataFormat::Float32, true>();',
             '                // FP32 합산 reduction으로 내적의 부분합을 구합니다.\n'),
            ('                if (k0 != 0) {',
             '                // 앞서 계산한 K 구간의 FP32 부분합과 현재 구간의 값을 합칩니다.\n'),
            ('                    pack_reconfig_data_format(3);',
             '                    // 최종 구간에서 출력 dtype으로 pack합니다. BF16 경계에서 반올림됩니다.\n'),
        ],
    }
    manifest = []
    for relative, insertions in annotations.items():
        source = repo / relative
        original = source.read_text()
        annotated = original
        for anchor, comment in insertions:
            assert annotated.count(anchor) == 1, (relative, anchor, annotated.count(anchor))
            annotated = annotated.replace(anchor, comment + anchor, 1)
        if source.suffix == '.py':
            assert ast.dump(ast.parse(original)) == ast.dump(ast.parse(annotated))
        else:
            assert [line for line in annotated.splitlines() if not line.lstrip().startswith('//')] == [
                line for line in original.splitlines() if not line.lstrip().startswith('//')]
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(annotated)
        assert source.read_text() == original
        manifest.append({'original': str(source), 'annotated': str(destination),
            'original_sha256': hashlib.sha256(original.encode()).hexdigest(),
            'annotated_sha256': hashlib.sha256(annotated.encode()).hexdigest(), 'comments_only': True})
    (target / 'annotation_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    generator = ast.parse((repo / 'experiments/build_qwen_kv_live_notebook.py').read_text())
    source = next(node.value for node in ast.walk(generator)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith('npu_code = r"""'))
    path = repo / 'notebooks/qwen_kv_layer_error_ko.ipynb'
    notebook = nbformat.read(path, 4)
    cell = next(cell for cell in notebook.cells if cell.cell_type == 'code' and cell.source.startswith('npu_code = r"""'))
    old_worker = ast.parse(cell.source).body[0].value.value
    new_worker = ast.parse(source).body[0].value.value
    assert ast.dump(ast.parse(old_worker)) == ast.dump(ast.parse(new_worker))
    outputs_before = json.dumps(cell.outputs, sort_keys=True)
    cell.source = source
    assert json.dumps(cell.outputs, sort_keys=True) == outputs_before
    explanation = nbformat.v4.new_markdown_cell('''### Torch와 실제 Tenstorrent 연산을 구분해서 읽기

이 NPU 실행 경로는 **TTML → TTNN → TT-Metal C++ 커널**입니다. Torch 모델을 XLA로 변환하는 경로를 사용하지 않습니다.

| 코드 위치 | 실제 역할 |
|---|---|
| `torch.load`, `safe_open`, 가중치 해시 | CPU에서 파일·가중치를 읽고 같은 데이터인지 확인 |
| `Tensor.from_numpy`, `ttnn.from_torch` | 호스트 데이터를 Tenstorrent 장치 텐서로 업로드 |
| `conditioner.forward` | vision·embedding·Qwen 신경망 계산을 TTML/TTNN으로 실행 |
| `DirectLinear.apply` → `native_linear` | Q/K/V projection을 직접 작성한 SFPU device kernel로 실행 |
| `ttnn.multiply/add`, `VisionSDPA` | NPU에서 RoPE·attention 등을 계산 |
| `ttnn.to_torch` → `torch.save` | NPU의 실제 결과를 CPU로 읽고 보존 |

**Q/K/V의 실제 호출 흐름**

```text
OfficialRecipeQwenConditioner.forward
  → TTMLQwenLanguage.block
    → self.linear(... q_proj / k_proj / v_proj)
      → DirectLinear.apply
        → sfpu_linear.linear
          → ttnn.generic_op(ProgramDescriptor(...))
            → sfpu_linear_reader.cpp / compute.cpp / writer.cpp
```

핵심 연산에 한국어 주석을 붙인 읽기용 원본 사본입니다. 아래 사본은 실행 경로로 등록하지 않았으며, 실제 모델 소스의 알고리즘은 그대로 유지했습니다.

- [전체 순전파 연결](qwen_npu_annotated_ko/tenstorrent/official_recipe_conditioner.py)
- [Qwen 층·Q/K/V·RoPE·attention](qwen_npu_annotated_ko/tenstorrent/ttml_qwen_language.py)
- [TTML projection과 역전파 연결](qwen_npu_annotated_ko/tenstorrent/ttml_linear.py)
- [TTNN에서 C++ 커널을 실행하는 코드](qwen_npu_annotated_ko/tenstorrent/sfpu_linear.py)
- [실제 Tensix SFPU 곱셈·누산 C++ 커널](qwen_npu_annotated_ko/tenstorrent/kernels/sfpu_linear_compute.cpp)

주석만 추가했으므로 NPU를 재실행하지 않았습니다. 기존 실제 실행 출력과 L1/L2 추가 계산 출력은 유지했습니다. Python 사본은 AST가 원본과 같은지, C++ 사본은 주석 이외 코드가 같은지 확인했습니다.
''')
    explanation.id = 'qwen-npu-korean-guide'
    notebook.cells = [old for old in notebook.cells if old.id != explanation.id]
    index = next(i for i, old in enumerate(notebook.cells) if old is cell)
    notebook.cells.insert(index+1, explanation)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    rendered, _ = HTMLExporter().from_notebook_node(notebook)
    path.with_suffix('.html').write_text(rendered)
    print(json.dumps({'notebook': str(path), 'annotated_source_files': len(manifest),
        'original_sources_unchanged': True, 'NPU_worker_algorithm_unchanged': True,
        'actual_execution_outputs_preserved': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
