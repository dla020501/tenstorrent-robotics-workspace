"""장치 예약과 비교 조건이 잘못된 병렬 실행을 막는지 검사한다."""
import pytest
import json
import os
from fastapi import HTTPException
from decplm_mujoco.web import app as web


def test_job_reports_real_evaluation_progress_after_optimizer_update(tmp_path):
    (tmp_path/'job.json').write_text(json.dumps({'status':'running','pid':os.getpid()}))
    (tmp_path/'status.json').write_text(json.dumps({'phase':'PPO 학습 / 가중치 갱신','iteration':4,'current':4,'total':4}))
    child=tmp_path/'evaluations/iteration-000004';child.mkdir(parents=True)
    (child/'status.json').write_text(json.dumps({'status':'running','phase':'물리 평가 / 정책 추론','current':271,'total':750}))
    row=web.job_record(tmp_path)
    assert row['progress']['phase'].startswith('중간 평가')
    assert row['progress']['current']==271 and row['progress']['total']==750
    assert row['progress']['iteration']==4


@pytest.fixture
def devices(monkeypatch):
    monkeypatch.setattr(web,'hardware_devices',lambda:[{'device_id':5,'current_link_width':8},{'device_id':13,'current_link_width':8},{'device_id':0,'current_link_width':1}])
    monkeypatch.setattr(web,'list_jobs',lambda:[])
    monkeypatch.setattr(web,'comparison_records',lambda:[])
    monkeypatch.setattr(web,'batch_records',lambda:[])


def test_distinct_device_can_run_while_another_device_is_busy(devices,monkeypatch):
    monkeypatch.setattr(web,'list_jobs',lambda:[{'status':'running','backend':'ttnn','device_id':5}])
    web.check_device_available('tt-xla',13)
    with pytest.raises(HTTPException) as error:web.check_device_available('tt-xla',5)
    assert error.value.status_code==409


def test_comparison_reserves_both_devices_between_stages(devices,monkeypatch):
    monkeypatch.setattr(web,'comparison_records',lambda:[{'status':'running','lanes':[{'device_id':5},{'device_id':13}]}])
    for device in [5,13]:
        with pytest.raises(HTTPException) as error:web.check_device_available('ttnn',device)
        assert error.value.status_code==409
    web.check_device_available('cpu',5)


def test_reproduction_evaluation_reserves_only_its_npu(devices,monkeypatch):
    monkeypatch.setattr(web,'batch_records',lambda:[{'status':'running','backend':'tt-xla','device_id':13}])
    with pytest.raises(HTTPException) as error:web.check_device_available('ttnn',13)
    assert error.value.status_code==409
    web.check_device_available('ttnn',5)
    web.check_device_available('cpu',13)


def test_comparison_rejects_same_device(devices):
    with pytest.raises(HTTPException) as error:web.create_comparison(web.ComparisonRequest(hybrid_device_id=5,npu_device_id=5))
    assert error.value.status_code==422


def test_comparison_requires_actual_x8_link(devices):
    with pytest.raises(HTTPException) as error:web.create_comparison(web.ComparisonRequest(hybrid_device_id=0,npu_device_id=13))
    assert error.value.status_code==422


def test_comparison_rejects_nonexistent_device(devices):
    with pytest.raises(HTTPException) as error:web.check_device_available('ttnn',31)
    assert error.value.status_code==422
