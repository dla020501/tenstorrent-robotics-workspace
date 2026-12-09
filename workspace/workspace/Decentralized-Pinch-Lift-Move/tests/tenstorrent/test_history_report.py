"""표시하는 코드·대조본의 진위와 소스 공개 범위를 확인한다."""
import hashlib
import pytest
from fastapi.testclient import TestClient
from decplm_mujoco.history_report import history_report,source_report,FILES
from decplm_mujoco.paths import ROOT
from decplm_mujoco.web.app import app


def test_source_equals_real_file_and_hash():
    for file_id,(relative,_,_) in FILES.items():
        row=source_report(file_id)
        actual=(ROOT/relative).read_bytes()
        assert row['current_source']==actual.decode()
        assert row['sha256']==hashlib.sha256(actual).hexdigest()
        for symbol in row['symbols']:
            assert 1<=symbol['line']<=symbol['end_line']<=row['line_count']


def test_baseline_distinguishes_changed_added_and_unchanged_files():
    modified=source_report('backend');added=source_report('npu_math');unchanged=source_report('policy')
    assert modified['change_type']=='modified' and modified['baseline_source']!=modified['current_source']
    assert modified['baseline_sha256']==hashlib.sha256(modified['baseline_source'].encode()).hexdigest()
    assert added['change_type']=='added' and added['baseline_source'] is None
    assert added['unified_diff'].startswith('--- /dev/null')
    assert unchanged['change_type']=='unchanged' and unchanged['unified_diff']==''


def test_issue_links_only_refer_to_registered_files():
    report=history_report(jobs=[])
    ids={row['id'] for row in report['files']}
    assert {'cache','full_npu','paper_goal','optimizer_init','cpu_physx'} <= {e['id'] for e in report['events']}
    for event in report['events']:
        assert set(event['files'])<=ids
        assert event['problem'] and event['cause'] and event['actions'] and event['result']
    assert next(e for e in report['events'] if e['id']=='access')['files']==[]
    assert next(e for e in report['events'] if e['id']=='full_npu')['status']=='improved'


@pytest.mark.parametrize('file_id',['unknown','%2e%2e','settings.json','%2e%2e%2fetc%2fpasswd'])
def test_source_api_does_not_expose_arbitrary_files(file_id):
    with TestClient(app) as client:
        response=client.get('/api/history/files/'+file_id)
        assert response.status_code==404


def test_code_api_plain_text_and_json_agree():
    with TestClient(app) as client:
        result=client.get('/api/history/files/backend')
        raw=client.get('/api/history/files/backend/raw')
        assert result.status_code==raw.status_code==200
        assert raw.headers['content-type'].startswith('text/plain')
        assert raw.text==result.json()['current_source']
