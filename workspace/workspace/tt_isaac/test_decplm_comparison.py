"""Plot actual corners, preserve resume history, and separate reference success."""
from .storage import write_json
from .decplm_comparison import comparison
from .decplm_task_metrics import SUCCESS_CONTRACT


def save_run(root,identifier,controls,rows,**metadata):
    directory=root/'rollouts'/identifier;directory.mkdir(parents=True)
    write_json(directory/'status.json',{'id':identifier,'state':'running','controls':controls,
               'task_success':False,'success_contract':SUCCESS_CONTRACT,**metadata})
    with (directory/'worker.log').open('w') as stream:
        for control in rows:
            stream.write('CONTROL '+repr({'control':control,'simulation_seconds':control*.02,
                'box_bottom_height':.02,'box_origin_height':.19,'lift_hold_seconds':0.})+'\n')
    return directory


def test_live_plot_does_not_use_root_height_or_incomplete_future_record(tmp_path):
    path=save_run(tmp_path,'native',2,[1,2,3])
    with (path/'worker.log').open('a') as stream:stream.write("CONTROL {'control': 4")
    result=comparison(tmp_path,'native')
    assert [r['control'] for r in result['native']['rows']]==[1,2]
    assert all(r['lowest_corner_m']==.02 for r in result['native']['rows'])
    assert result['reference'] is None


def test_reference_success_cannot_grant_native_success_and_resumes_keep_prefix(tmp_path):
    save_run(tmp_path,'parent',2,[1,2])
    save_run(tmp_path,'child',4,[3,4],resumed_from='parent',resumed_at_control=2)
    ref=tmp_path/'reference/physx-nominal-compare-01'
    write_json(ref/'status.json',{'id':'cpu','state':'finished','source_unchanged':True,
               'physics_backend':'ovphysx-cpu-reference','reference_task_success':True,
               'original_isaaclab_equivalence':False})
    write_json(ref/'measurements.json',[{'control':1,'simulation_seconds':.02,
               'box_bottom_height':.12,'lift_hold_seconds':.5}])
    result=comparison(tmp_path,'child')
    assert [r['control'] for r in result['native']['rows']]==[1,2,3,4]
    assert result['reference']['reference_task_success']
    assert not result['native']['task_success'] and not result['native_success_inferred_from_reference']


def test_historical_root_only_evidence_is_not_plotted_as_box_bottom(tmp_path):
    save_run(tmp_path,'historical',2,[1,2],success_contract='legacy-payload-root-height')
    result=comparison(tmp_path,'historical')
    assert result['native']['rows']==[]
    assert result['native']['legacy_height_rows_omitted']==2
