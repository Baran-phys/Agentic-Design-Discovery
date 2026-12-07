"""Actual stdio MCP round trip through a separate SDK-enabled interpreter."""
import os
from pathlib import Path
import subprocess
import sys
import pytest


def test_all_eight_tools_over_stdio(tmp_path):
    # Preserve the virtualenv executable path; resolving its symlink selects the
    # base interpreter and loses the virtualenv's installed SDK.
    python = Path(os.environ.get("AGENTICDD_MCP_TEST_PYTHON", ".venv-mcp/bin/python")).absolute()
    if not python.exists():
        pytest.skip("MCP integration interpreter is not configured")
    code = r'''
import asyncio, json, os, sys, time
from pathlib import Path
from mcp import Client
from mcp.client.stdio import StdioServerParameters
async def main():
    root = Path(sys.argv[1])
    p = root/'package'
    jobs = root/'jobs'
    async with Client(StdioServerParameters(command=sys.executable,args=['-m','agenticdd.mcp'],env=dict(os.environ))) as client:
        tools=await client.list_tools()
        assert {t.name for t in tools.tools} == {'scaffold','formulation','fit_review','validate','run','inspect','cancel','verify'}
        async def call(name, args):
            response=await client.call_tool(name,args)
            assert not response.is_error, response
            assert response.structured_content is not None
            return response.structured_content
        await call('scaffold', {'destination':str(p),'template':'determinant'})
        assert (await call('validate', {'package':str(p)}))['valid']
        status=await call('formulation', {'package':str(p),'action':'status'})
        assert status['ready'] is False
        # Explicit legacy compatibility: the incomplete v2 cannot run.
        refused=await client.call_tool('run', {'package':str(p),'jobs_root':str(jobs)})
        assert refused.is_error
        import shutil
        from agenticdd.package import seal_package
        shutil.rmtree(p/'formulation')
        # Explicit historical lifecycle transport; current run.v2 fit pause is
        # exercised in the next test and test_fit_review_host_interfaces.
        historical=json.loads((p/'run.json').read_text())
        historical['schema_version']='agenticdd.run.v1'
        historical.pop('fit_review',None)
        (p/'run.json').write_text(json.dumps(historical))
        seal_package(p)
        launched=await call('run', {'package':str(p),'jobs_root':str(jobs)})
        result={}
        for _ in range(150):
            result=await call('inspect', {'job_id':launched['job_id'],'jobs_root':str(jobs)})
            if result['status'] in ('completed','failed','validation_failed','timed_out'): break
            await asyncio.sleep(.1)
        assert result['status']=='completed', result
        assert (await call('cancel', {'job_id':launched['job_id'],'jobs_root':str(jobs)}))['status']=='completed'
        certificate=root/'known.json'
        certificate.write_text(json.dumps({'schema_version':'agenticdd.tensor-certificate.v1',
            'problem_id':'determinant-2-q-rank-at-most-2-v1','field':'Q',
            'factors':[[['1','0'],['0','1']],[['0','-1'],['1','0']]]}))
        assert (await call('verify', {'problem_id':'determinant-2-q-rank-at-most-2-v1','candidate':str(certificate)}))['valid']
    print('eight stdio tools passed')
asyncio.run(main())
'''
    env = dict(os.environ, PYTHONPATH=str(Path("src").resolve()), AGENTICDD_WORKER_PYTHON=sys.executable)
    result = subprocess.run([str(python), "-c", code, str(tmp_path)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "eight stdio tools passed" in result.stdout


@pytest.mark.parametrize('historical_run', [False, True], ids=['current-fit-gate', 'historical-run-downgrade-rejected'])
def test_v3_workflow_over_stdio_with_executed_checks(tmp_path, historical_run):
    """Review identities are explicit test attestations, not real study approvals."""
    python = Path(os.environ.get("AGENTICDD_MCP_TEST_PYTHON", ".venv-mcp/bin/python")).absolute()
    if not python.exists():
        pytest.skip("MCP integration interpreter is not configured")
    code = r'''
import asyncio, json, os, sys
from pathlib import Path
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from agenticdd.formulation.examples import determinant_draft_artifacts
from correction_fixtures import reflection_answer, semantic_answer, explicit_feedback, structure_answer, critic_answer, diagnosis_answer
from host_execution_fixtures import attach_execution
async def main():
    package = Path(sys.argv[1])/'v3-package'
    source_data = Path(sys.argv[1])/'parameters.json'
    source_data.write_text('{"dimension":2,"rank_bound":2}')
    async with Client(StdioServerParameters(command=sys.executable,args=['-m','agenticdd.mcp'],env=dict(os.environ))) as client:
        async def call(action, **kwargs):
            if action in ('submit','revise') and kwargs.get('stage') in ('clauses','symbols','targets','derivations','implementation'):
                prompt=(await call('prompt',stage='author_'+kwargs['stage']))['issued_prompt']
                kwargs['artifact']=json.loads(json.dumps(kwargs['artifact']))
                kwargs['artifact']['_authoring']={'prompt_id':prompt['prompt_id'],'dispositions':[
                    {'id':row['id'],'decision':'used','rationale':'Synthetic transport author uses the example boundaries while preserving every captured requirement.'}
                    for row in prompt['retrieval']['results']]}
            response=await client.call_tool('formulation', dict(package=str(package),action=action,**kwargs))
            assert not response.is_error, response
            return response.structured_content
        response=await client.call_tool('scaffold', {'destination':str(package),'template':'determinant',
            'data_files': {str(source_data):'data/parameters.json'},
            'formulation_policy':{'author_context_id':'integration-test-author','check_wall_seconds':60,'qualification_wall_seconds':60}})
        assert not response.is_error, response
        historical_run=sys.argv[2]=='historical'
        if historical_run:
            # Current authoring must reject a numerical protocol downgrade;
            # historical lifecycle support cannot bypass the new fit gate.
            historical=json.loads((package/'run.json').read_text())
            historical['schema_version']='agenticdd.run.v1'
            historical.pop('fit_review',None)
            (package/'run.json').write_text(json.dumps(historical))
        draft=determinant_draft_artifacts(package)
        for parameter in draft['stages']['symbols']['parameters']:
            parameter.pop('value')
            parameter['source_binding']={'path':'data/parameters.json','format':'json',
                'pointer':'/dimension' if parameter['id']=='n' else '/rank_bound'}
        for name, value in draft['proposed_files'].items(): (package/name).write_text(value)
        async def reflect(stage, low_confidence=False):
            prompt=(await call('prompt',stage=stage))['issued_prompt']
            artifact=reflection_answer(prompt)
            if low_confidence:
                artifact['responses'][1]['confidence']=4
                artifact['responses'][1]['assessment']='Synthetic transport-test uncertainty requiring an explicit synthetic user reply.'
            return await call('reflect',stage=stage,artifact=artifact)
        async def semantic(stage):
            status=await call('status')
            execution=status['stages']['checks'].get('receipt') if stage=='implementation' else None
            prompt=(await call('prompt',stage='semantic_'+stage))['issued_prompt']
            return await call('semantic',stage=stage,artifact=semantic_answer(prompt,execution))
        async def review(stage):
            status=await call('status')
            artifact={'decision':'approve','reviewed_digest':status['reviews'][stage]['reviewed_digest'],
                'assessment':{topic:'Test attestation exercises the transport gate only; no independent scientific review is claimed.'
                    for topic in status['reviews'][stage]['required_topics']},'findings':[],
                'reviewer':{'context_id':'integration-test-'+stage,'author_context_id':'integration-test-author',
                    'fresh_context':True,'mode':'attested'}}
            return await call('review',stage=stage,artifact=artifact)
        for stage in ('clauses','symbols','targets','derivations','retrieval'):
            await call('submit',stage=stage,artifact=draft['stages'][stage])
            if stage!='retrieval':
                reflected=await reflect(stage,low_confidence=stage=='symbols')
                if stage=='symbols':
                    pending=reflected['corrections']['reflections'][stage]
                    assert pending['status']=='awaiting_user_feedback',reflected
                    assert reflected['next_actions'][0]['stage']=='critique_symbols',reflected
                    critic=(await call('prompt',stage='critique_symbols'))['issued_prompt']
                    critiqued=await call('critique',stage='symbols',artifact=attach_execution(package,critic,critic_answer(critic),'critique'))
                    assert critiqued['next_actions'][0]['requires_user'],critiqued
                    pending=critiqued['corrections']['reflections'][stage]
                    resolved=await call('feedback',stage=stage,artifact=explicit_feedback(pending,'keep'))
                    assert resolved['corrections']['reflections'][stage]['passed'],resolved
        detector=(await call('prompt',stage='structure_detection'))['issued_prompt']
        detected=await call('submit',stage='structure',artifact=structure_answer(detector))
        assert detected['next_actions']==[{'action':'prompt','stage':'structure'}], detected
        await reflect('structure')
        await semantic('mathematics')
        await review('mathematics')
        # Deliberately break only the domain adapter. The first execution must
        # discover the defect, and a source-only repair must face the same tests.
        (package/'problem.py').write_text('def build_adapter(spec):\n    return None\n')
        for stage in ('implementation','checks','qualification'):
            await call('submit',stage=stage,artifact=draft['stages'][stage])
        assert json.loads((package/'spec.json').read_text())['parameters']=={'n':2,'rank':2}
        await reflect('implementation')
        frozen=(await call('status'))['frozen_tests']['sha256']
        broken=await call('check',stage='checks')
        assert not broken['stages']['checks']['executed_passed'],broken
        action=broken['next_actions'][0]
        assert action['action']=='prompt' and action['stage']=='debug_code',broken
        assert action['repair_evidence']['observed']['kind']=='raised',action
        assert action['repair_evidence']['witness_count']==broken['counterexamples']['count'],action
        failure=json.loads((package/'formulation/workflow.json').read_text())['events'][-1]['artifact']
        assert failure['frozen_test_seal']==frozen and not failure['frozen_test_qualification']['qualified'],failure
        assert not failure['semantic_checks']['passed'],failure
        debug=(await call('prompt',stage='debug_code'))['issued_prompt']
        await call('diagnose',stage='implementation',artifact=attach_execution(package,debug,diagnosis_answer(debug),'debug'))
        original_tests=(package/'checks.py').read_bytes()
        (package/'problem.py').write_text(draft['proposed_files']['problem.py'])
        await call('revise',stage='implementation',artifact=draft['stages']['implementation'],
                   reason='Restore the actual domain adapter after the executed frozen suite rejected the broken constructor.')
        for stage in ('checks','qualification'):
            await call('submit',stage=stage,artifact=draft['stages'][stage])
        await reflect('implementation')
        checked=await call('check',stage='checks')
        assert checked['stages']['checks']['executed_passed'],checked
        receipt=checked['stages']['checks']['receipt']
        assert checked['frozen_tests']['sha256']==frozen and receipt['frozen_test_seal']==frozen,checked
        assert receipt['frozen_test_qualification']['qualified'] and receipt['semantic_checks']['passed'],receipt
        assert (package/'checks.py').read_bytes()==original_tests
        attempts=json.loads((package/'formulation/frozen-tests/attempts.json').read_text())
        assert len(attempts)==2 and [attempt['qualified'] for attempt in attempts]==[False,True],attempts
        assert {attempt['seal_sha256'] for attempt in attempts}=={frozen}
        events=json.loads((package/'formulation/workflow.json').read_text())['events']
        assert {e['stage'] for e in events if e['kind']=='reflection'}=={'clauses','symbols','targets','derivations','structure','implementation'}
        assert any(e['kind']=='user_feedback' for e in events)
        assert any(e['kind']=='critique' for e in events)
        assert any(e['kind']=='diagnosis' for e in events)
        assert {e['stage'] for e in events if e['kind']=='author_prompt'}=={'clauses','symbols','targets','derivations','implementation'}
        assert receipt['counterexamples']['fresh_executed']==32
        if historical_run:
            refused=await client.call_tool('formulation',dict(package=str(package),action='check',stage='qualification'))
            assert refused.is_error,refused
            unchanged=await call('status')
            assert not unchanged['ready'] and not unchanged['stages']['qualification']['executed_passed']
            assert unchanged['stages']['checks']['executed_passed']
            assert unchanged['frozen_tests']['sha256']==frozen and (package/'checks.py').read_bytes()==original_tests
            print('rejected historical numerical downgrade in current stdio workflow')
            return
        qualified=await call('check',stage='qualification')
        if not historical_run:
            # Current execution must stop at its genuine numerical fit result;
            # a synthetic formulation reviewer cannot clear this agent gate.
            assert not qualified['stages']['qualification']['executed_passed'],qualified
            pending=qualified['stages']['qualification']['pending_execution']
            assert pending['pending'] and pending['status']=='fit_review_pending',pending
            assert pending['counters']['flow_fit_completed']==1,pending
            assert pending['counters'].get('reward_updates',0)==0,pending
            assert (package/'checks.py').read_bytes()==original_tests
            assert qualified['frozen_tests']['sha256']==frozen
            review=await client.call_tool('fit_review',dict(root=pending['review_root'],action='prompt',review_id=pending['review_id']))
            assert not review.is_error,review
            assert review.structured_content['task_role']=='flow_fit_review'
            assert set(review.structured_content['required_dimensions'])=={'raw','retracted','correlations','conditioning'}
            refused=await client.call_tool('formulation',dict(package=str(package),action='check',stage='seal'))
            assert refused.is_error,refused
            assert not qualified['ready']
            print('executed current stdio workflow pending at fit review')
            return
asyncio.run(main())
'''
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path("src").resolve()),str(Path("tests").resolve())]), AGENTICDD_WORKER_PYTHON=sys.executable)
    mode = 'historical' if historical_run else 'current'
    result = subprocess.run([str(python), "-c", code, str(tmp_path), mode], env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = ('rejected historical numerical downgrade in current stdio workflow' if historical_run else
                'executed current stdio workflow pending at fit review')
    assert expected in result.stdout
