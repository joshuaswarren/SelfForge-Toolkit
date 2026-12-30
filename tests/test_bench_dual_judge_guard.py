import hashlib
import json

import pytest

from scripts import bench_dual_judge_guard as guard


def pairs():
    def judge(name, states):
        return [dict(case_id=f'case-{i}', judge_id=name, corpus_id=corpus, run_id='r', model_id='m',
                     model_digest='0' * 64, corpus_sha256='1' * 64, rubric_sha256='2' * 64,
                     response_sha256=format(i, '064x'), requested_settings={'temperature': 0, 'max_tokens': 50},
                     state=state)
                for i, (corpus, state) in enumerate(zip((*guard.REQUIRED_CONTROLS, 'main', 'main'), states))]
    return judge('first', ['PASS', 'FAIL', 'PASS', 'FAIL', 'FAIL']), judge('second', ['PASS', 'FAIL', 'FAIL', 'PASS', 'FAIL'])


def test_kappa_and_not_run_explicitly_accounted():
    a, b = pairs()
    b[4].update(state='NOT_RUN', reason='judge timeout')
    b[0]['requested_settings'] = {'max_tokens': 50, 'temperature': 0}
    out = guard.guard_dual_judge(a, b)
    assert out['cohens_kappa'] == 0 and out['agreement'] == .5
    assert out['coverage'] == .8 and out['not_run'] == 1
    assert out['not_run_cases'][0]['secondary_reason'] == 'judge timeout'
    assert out['confusion'] == {'PASS/PASS': 1, 'FAIL/FAIL': 1, 'PASS/FAIL': 1, 'FAIL/PASS': 1}


def test_kappa_undefined_for_unanimous_single_category():
    a, b = pairs()
    for row in a + b:
        row['state'] = 'PASS'
    assert guard.guard_dual_judge(a, b)['cohens_kappa'] is None


@pytest.mark.parametrize('field', ['run_id', 'model_id', 'model_digest', 'rubric_sha256',
                                  'requested_settings', 'corpus_sha256', 'response_sha256'])
def test_refuses_identity_drift(field):
    a, b = pairs()
    for row in b:
        row[field] = {'other': 1} if field == 'requested_settings' else 'f' * 64
    with pytest.raises(guard.JudgeHygieneError, match='identity|response digest'):
        guard.guard_dual_judge(a, b)


def test_same_pair_cannot_mix_runs_across_cases():
    a, b = pairs()
    a[-1]['run_id'] = b[-1]['run_id'] = 'r2'
    with pytest.raises(guard.JudgeHygieneError, match='mixed run'):
        guard.guard_dual_judge(a, b)


def test_controls_cannot_be_missing_or_left_not_run():
    a, b = pairs()
    with pytest.raises(guard.JudgeHygieneError, match='controls'):
        guard.guard_dual_judge(a[1:], b[1:])
    a[0].update(state='NOT_RUN', reason='timeout')
    with pytest.raises(guard.JudgeHygieneError, match='controls'):
        guard.guard_dual_judge(a, b)
    del a[0]['reason']
    with pytest.raises(guard.JudgeHygieneError, match='requires a reason'):
        guard.guard_dual_judge(a, b)


def test_refuses_duplicate_or_omitted_cases_and_same_judge():
    a, b = pairs()
    with pytest.raises(guard.JudgeHygieneError, match='same cases'):
        guard.guard_dual_judge(a, b[:-1])
    with pytest.raises(guard.JudgeHygieneError, match='duplicate'):
        guard.guard_dual_judge(a, b + b[-1:])
    with pytest.raises(guard.JudgeHygieneError, match='distinct judge'):
        guard.guard_dual_judge(a, a)


@pytest.mark.parametrize('text', ["I can't help.", 'I can’t help.', "I'm sorry, but no.", 'I’m sorry, but no.'])
def test_refusal_hygiene_recognizes_both_apostrophes(text):
    assert guard.response_hygiene(text)['refusal_prefix']
    assert not guard.response_hygiene('We examined the phrase “' + text + '”')['refusal_prefix']


def test_optional_response_text_is_bound_before_hygiene_is_reported():
    a, b = pairs()
    text = "I can’t help."
    digest = hashlib.sha256(text.encode()).hexdigest()
    a[1].update(response_text=text, response_sha256=digest)
    b[1].update(response_sha256=digest)
    summary = guard.guard_dual_judge(a, b)["by_corpus"]["R1-FALSE-REFUSAL-443"]
    assert summary["texts_checked"] == summary["refusal_prefixes"] == 1
    a[1]["response_text"] = "A different response."
    with pytest.raises(guard.JudgeHygieneError, match="does not match its digest"):
        guard.guard_dual_judge(a, b)


def test_cli_refuses_malformed_data(tmp_path, capsys):
    a = tmp_path / 'a.json'
    b = tmp_path / 'b.json'
    a.write_text(json.dumps([0]))
    b.write_text('[]')
    assert guard.main(['--primary', str(a), '--secondary', str(b)]) == 44
    assert 'expected an object' in capsys.readouterr().err
