"""TT-MLIR에서 바꾼 실제 좌표 열거 루프를 추출·컴파일해 검증한다.

전체 MLIR 컴파일러 빌드와 구분한다. 원본 NPU 패딩 출력이 원래 루프의
좌표와 같은지도 대조하고 수정 루프는 독립 행 우선 좌표 기준과 비교한다.
"""
import itertools
import json
from pathlib import Path
import random
import subprocess

from decplm_mujoco.paths import OUTPUTS


def loop(source):
    start = source.index('      llvm::SmallVector<int64_t> flatIndices;', source.index('class StableHLOToTTIROpPadOpConversionPattern'))
    end = source.index('      auto inputType =', start)
    return source[start:end]


def main():
    directory = OUTPUTS/'reproduction/nn_kernel_fixes_20261020'
    checkout = directory/'upstream/tt-mlir'
    relative = 'lib/Conversion/StableHLOToTTIR/StableHLOToTTIRPatterns.cpp'
    original = subprocess.check_output(['git', '-C', str(checkout), 'show', 'HEAD:'+relative], text=True)
    modified = (checkout/relative).read_text()
    header = '''#include <iostream>
#include <vector>
#include <cstdint>
namespace llvm { template<class T> struct SmallVector : std::vector<T> {
  using std::vector<T>::vector;
  template<class I> void append(I first, I last) { this->insert(this->end(), first, last); }
}; }
'''
    cpp = header
    for name, source in [('before', original), ('after', modified)]:
        cpp += f'''std::vector<int64_t> {name}(std::vector<int64_t> counters,
    std::vector<int64_t> lowerbounds, std::vector<int64_t> upperbounds,
    std::vector<int64_t> steps) {{
{loop(source)}
return flatIndices;
}}
'''
    cpp += '''int main() {
  int rank;
  while (std::cin >> rank) {
    std::vector<int64_t> lo(rank), hi(rank), step(rank);
    for (auto& v : lo) std::cin >> v;
    for (auto& v : hi) std::cin >> v;
    for (auto& v : step) std::cin >> v;
    for (auto result : {before(lo,lo,hi,step), after(lo,lo,hi,step)}) {
      for (auto v : result) std::cout << v << ' ';
      std::cout << '\\n';
    }
  }
}
'''
    (directory/'compiled-pad-loop.cpp').write_text(cpp)
    subprocess.run(['/usr/bin/g++', '-std=c++17', '-O1', str(directory/'compiled-pad-loop.cpp'), '-o', str(directory/'compiled-pad-loop')], check=True)
    generator = random.Random(20261020)
    cases = []
    for shape in [(1,1,2,2), (1,1,2,3), (2,2,2,3)]:
        cases.append((shape, (0,0,1,1), (0,0,1,1), (0,0,1,1)))
    for _ in range(120):
        rank = generator.randint(1, 5)
        cases.append(tuple(tuple(generator.randint(a, b) for _ in range(rank))
                           for a, b in [(1, 4), (0, 2), (0, 2), (0, 2)]))
    payload = []
    for shape, low, high, interior in cases:
        upper = [low[i]+(shape[i]-1)*(interior[i]+1)+1 for i in range(len(shape))]
        payload.append(' '.join(map(str, [len(shape), *low, *upper, *[v+1 for v in interior]])))
    output = subprocess.check_output([str(directory/'compiled-pad-loop')], input='\n'.join(payload)+'\n', text=True).splitlines()
    observations = json.loads((directory/'pad-direct-before.json').read_text())
    mismatches = 0
    checks = []
    for index, (shape, low, high, interior) in enumerate(cases):
        before, after = [list(map(int, output[2*index+j].split())) for j in range(2)]
        oracle = list(itertools.chain.from_iterable(tuple(low[i]+coord[i]*(interior[i]+1) for i in range(len(shape)))
                    for coord in itertools.product(*[range(n) for n in shape])))
        assert after == oracle, (shape, after, oracle)
        mismatches += before != oracle
        if index < 3:
            outshape = [low[i]+high[i]+shape[i]+(shape[i]-1)*interior[i] for i in range(len(shape))]
            flat = [0.] * __import__('math').prod(outshape)
            for j in range(len(before)//len(shape)):
                dest = 0
                for dim in range(len(shape)):
                    dest = dest*outshape[dim]+before[j*len(shape)+dim]
                flat[dest] = float(j+1)
            def flatten(value):
                if isinstance(value, list):
                    return list(itertools.chain.from_iterable(flatten(v) for v in value))
                return [value]
            assert flat == flatten(observations[index]['npu'])
            checks.append({'shape': shape, 'original_cpp_loop_matches_observed_npu': True,
                           'modified_cpp_loop_matches_oracle': True})
    report = {'passed': True, 'compiled_source_loop_cases': len(cases),
              'original_loop_mismatches': mismatches, 'npu_counterexamples': checks,
              'scope': '실제 변경한 C++ 좌표 루프의 추출 컴파일 검사. 전체 TT-MLIR 빌드·lit 통과를 뜻하지 않습니다.',
              'tested_padding': '양수 입력 크기·비음수 edge/interior padding·rank1~5'}
    (directory/'pad-index-verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
