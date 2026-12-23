#!/usr/bin/env python3
"""Download, verify, normalize, and export the two replay samples.

Requirements: Python 3.10+, Git, and Git LFS. Raw source files are kept under
outputs/data/raw and are not required to run the already-built app.
"""

import csv
import hashlib
import json
import os
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
DFL_API = 'https://api.figshare.com/v2/articles/28196177'
DFL_FILES = {
    'match': {'id': 51643475, 'name': 'DFL_02_01_matchinformation_DFL-COM-000001_DFL-MAT-J03WMX.xml', 'size': 11930, 'md5': 'bc5d5b21dbcf36aa30f4cd0428309f6b'},
    'events': {'id': 51643493, 'name': 'DFL_03_02_events_raw_DFL-COM-000001_DFL-MAT-J03WMX.xml', 'size': 776578, 'md5': '2d88e180a1f63c7e4157feb980fc7255'},
    'positions': {'id': 51643514, 'name': 'DFL_04_03_positions_raw_observed_DFL-COM-000001_DFL-MAT-J03WMX.xml', 'size': 418524833, 'md5': 'e4273a2adf5dbd9d4ec42def2f01905c'},
}
SKILLCORNER_URL = 'https://github.com/SkillCorner/opendata.git'
SKILLCORNER_COMMIT = '4340d274572876239c154c90bc507a9b3250a656'
SKILLCORNER_MATCH = '1874553'
SKILLCORNER_FILES = {
    'tracking_extrapolated': {'path': 'data/matches/1874553/1874553_tracking_extrapolated.jsonl', 'size': 90729279, 'sha256': 'ea97f58f8eaad925feaeacc6395ec24860dd80027af8a89450276adebd29d265'},
    'match': {'path': 'data/matches/1874553/1874553_match.json', 'size': 33730, 'sha256': 'e6974e402779d8be44e75bf88ef2a3acfd4d025b87b3fc57f518fa826a645ad8'},
    'dynamic_events': {'path': 'data/matches/1874553/1874553_dynamic_events.csv', 'size': 4743774, 'sha256': 'aee56ed57eade4c93a5b5972a022ee3406f46007c968c48db915276093196cf6'},
}
TRACKING_SCHEMA = 'touchline-tracking-1.0'


def fetch_json(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'Touchline-sample-import/1.0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def hash_file(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url, path, expected_size, algorithm, expected_hash):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == expected_size and hash_file(path, algorithm) == expected_hash:
        return
    partial = path.with_suffix(path.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'Touchline-sample-import/1.0'})
    digest = hashlib.new(algorithm)
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as target:
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError(f'Verification failed for {path.name}: received {size} bytes / {digest.hexdigest()}.')
        partial.replace(path)
    finally:
        if partial.exists():
            partial.unlink()


def download_dfl():
    article = fetch_json(DFL_API)
    if article.get('id') != 28196177 or article.get('version') != 1:
        raise ValueError('DFL Figshare item or pinned version changed; review its provenance before importing.')
    license_url = article.get('license', {}).get('url', '')
    if 'creativecommons.org/licenses/by/4.0' not in license_url.lower():
        raise ValueError(f'Unexpected DFL data license: {article.get("license")}')
    files = {item['id']: item for item in article.get('files', [])}
    result = {}
    for key, expected in DFL_FILES.items():
        actual = files.get(expected['id'])
        if not actual or actual['name'] != expected['name'] or actual['size'] != expected['size'] or actual.get('computed_md5') != expected['md5']:
            raise ValueError(f'DFL Figshare metadata changed for the pinned {key} file.')
        path = RAW / 'dfl' / expected['name']
        download_verified(actual['download_url'], path, expected['size'], 'md5', expected['md5'])
        result[key] = path
    return article, result


def download_skillcorner():
    repo = RAW / 'skillcorner-opendata'
    RAW.mkdir(parents=True, exist_ok=True)
    if not (repo / '.git').exists():
        if repo.exists() and any(repo.iterdir()):
            raise ValueError(f'{repo} already exists but is not the expected Git checkout; move it aside and rerun.')
        env = os.environ.copy()
        env['GIT_LFS_SKIP_SMUDGE'] = '1'
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', SKILLCORNER_URL, str(repo)], check=True, env=env)
        subprocess.run(['git', '-C', str(repo), 'fetch', '--depth=1', 'origin', SKILLCORNER_COMMIT], check=True, env=env)
        subprocess.run(['git', '-C', str(repo), 'checkout', SKILLCORNER_COMMIT], check=True, env=env)
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    remote = subprocess.check_output(['git', '-C', str(repo), 'remote', 'get-url', 'origin'], text=True).strip().rstrip('/')
    if revision != SKILLCORNER_COMMIT or remote not in {SKILLCORNER_URL, 'https://github.com/SkillCorner/opendata'}:
        raise ValueError('SkillCorner checkout is not the pinned public repository revision.')
    license_text = (repo / 'LICENSE').read_text(encoding='utf-8', errors='replace')
    readme_text = (repo / 'README.md').read_text(encoding='utf-8', errors='replace')
    if 'MIT License' not in license_text or 'MIT' not in readme_text:
        raise ValueError('SkillCorner repository license marker changed; review before redistribution.')
    match_dir = repo / 'data' / 'matches' / SKILLCORNER_MATCH
    include = ','.join(item['path'] for item in SKILLCORNER_FILES.values())
    subprocess.run(['git', '-C', str(repo), 'lfs', 'install', '--local'], check=True)
    subprocess.run(['git', '-C', str(repo), 'lfs', 'pull', '--include', include], check=True)
    result = {}
    for key, expected in SKILLCORNER_FILES.items():
        path = repo / expected['path']
        if not path.is_file() or path.stat().st_size != expected['size'] or hash_file(path, 'sha256') != expected['sha256']:
            raise ValueError(f'SkillCorner checksum or size mismatch for {expected["path"]}.')
        result[key] = path
    return result


def validate_match(data):
    players = [track for track in data['tracks'] if track['team'] != 'ball']
    balls = [track for track in data['tracks'] if track['team'] == 'ball']
    if len(players) != 22 or len(balls) != 1:
        raise ValueError(f'Expected 22 players + ball; got {len(players)} players and {len(balls)} balls.')
    for track in data['tracks']:
        previous_time = -1
        for time, x, y, speed, *_ in track['data']:
            if time <= previous_time or not (x is None or (-2 <= x <= data['pitch'][0] + 2 and -2 <= y <= data['pitch'][1] + 2)):
                raise ValueError(f'Invalid position or timestamp in {track["name"]}.')
            if speed is not None and (not isinstance(speed, (int, float)) or speed < 0):
                raise ValueError(f'Invalid speed in {track["name"]}.')
            previous_time = time


def write_js(path, variable, data):
    path.write_text(f'window.{variable}=' + json.dumps(data, separators=(',', ':'), ensure_ascii=False) + ';', encoding='utf-8')


def import_dfl(paths):
    match_root = ET.parse(paths['match']).getroot()
    general = match_root.find('.//General')
    if general is None or general.get('MatchId') != 'DFL-MAT-J03WMX':
        raise ValueError('The DFL match-information file does not describe the pinned match.')
    home_id, away_id = general.get('HomeTeamId'), general.get('GuestTeamId')
    home_name, away_name = general.get('HomeTeamName'), general.get('GuestTeamName')
    roster = {player.get('PersonId'): player for player in match_root.iter('Player')}
    start = datetime.fromisoformat('2023-05-27T13:37:50+00:00')
    end = start + timedelta(seconds=26)
    tracks = {}
    root = None
    for event, node in ET.iterparse(paths['positions'], events=('start', 'end')):
        if root is None:
            root = node
        if event != 'end' or node.tag != 'FrameSet':
            continue
        track_id, source_team = node.get('PersonId'), node.get('TeamId')
        if source_team != 'referee':
            team = 'ball' if source_team == 'BALL' else 'home' if source_team == home_id else 'away'
            player = roster.get(track_id, {})
            samples = []
            for frame in node:
                timestamp = datetime.fromisoformat(frame.get('T')).astimezone(timezone.utc)
                if start <= timestamp <= end:
                    speed = float(frame.get('S', '0')) / 3.6
                    samples.append([round((timestamp - start).total_seconds(), 2), round(float(frame.get('X')) + 52.5, 2), round(float(frame.get('Y')) + 34, 2), round(speed, 2)])
            if samples:
                tracks[track_id] = {
                    'id': track_id,
                    'name': 'Ball' if team == 'ball' else player.get('Shortname', track_id),
                    'number': player.get('ShirtNumber', ''),
                    'role': 'BALL' if team == 'ball' else player.get('PlayingPosition', ''),
                    'team': team,
                    'state': 'observed',
                    'source': 'DFL IDSSE / Sportec Solutions TRACAB Gen5',
                    'data': samples,
                }
        node.clear()
        if root is not None:
            root.clear()
    if len(tracks) != 23 or any(len(track['data']) != 651 for track in tracks.values()):
        raise ValueError('The DFL excerpt did not produce 22 full player tracks plus a full ball track at 25 Hz.')

    player_names = {player.get('PersonId'): player.get('Shortname', '') for player in roster.values()}
    events = []
    event_root = ET.parse(paths['events']).getroot()
    for event in event_root:
        stamp = event.get('EventTime')
        if not stamp or not len(event):
            continue
        seconds = (datetime.fromisoformat(stamp).astimezone(timezone.utc) - start).total_seconds()
        if not 0 <= seconds <= 26 or event[0].tag == 'Delete':
            continue
        player_id = next((item.get('Player') for item in event.iter() if item.get('Player')), None)
        x, y = event.get('X-Position'), event.get('Y-Position')
        events.append({'t': round(seconds, 2), 'type': event[0].tag, 'x': float(x) if x else None, 'y': float(y) if y else None, 'player': player_names.get(player_id, '')})
    events.sort(key=lambda item: item['t'])
    data = {
        'schemaVersion': TRACKING_SCHEMA,
        'coordinateSystem': {'units': 'metres', 'origin': 'top-left', 'xAxis': 'towards the right touchline when viewed from above', 'yAxis': 'towards the far touchline', 'pitch': [105, 68]},
        'match': f'{home_name} vs {away_name}', 'homeTeam': home_name, 'awayTeam': away_name,
        'score': general.get('Result').replace(':', '–'), 'date': '27 May 2023', 'period': '1st half',
        'kickoff': '13:37:50 UTC', 'duration': 26, 'fps': 25,
        'source': 'DFL IDSSE / Sportec Solutions TRACAB Gen5', 'license': 'CC BY 4.0',
        'speedSourceUnits': 'km/h; normalized to metres/second', 'pitch': [105, 68],
        'tracks': list(tracks.values()), 'events': events,
    }
    validate_match(data)
    coman = next(track for track in data['tracks'] if 'Coman' in track['name'])
    position = min(coman['data'], key=lambda sample: abs(sample[0] - 12))
    goal = next(event for event in events if event['type'] == 'ShotAtGoal')
    if goal['player'] != 'Kingsley Coman' or ((position[1] - goal['x']) ** 2 + (position[2] - goal['y']) ** 2) ** 0.5 >= 4:
        raise ValueError('DFL goal event does not align with the tracked shooter at the expected time.')
    return data


def import_skillcorner(paths):
    metadata = json.loads(paths['match'].read_text(encoding='utf-8'))
    roster = {player['id']: player for player in metadata['players']}
    start_frame, end_frame = 110, 370
    frames, tracks = [], {}
    with paths['tracking_extrapolated'].open(encoding='utf-8') as source:
        for line in source:
            frame = json.loads(line)
            if not start_frame <= frame.get('frame', -1) <= end_frame:
                continue
            frames.append(frame)
            for player in frame['player_data']:
                player_id = str(player['player_id'])
                player_info = roster.get(player['player_id'], {})
                track = tracks.setdefault(player_id, {
                    'id': player_id,
                    'name': player_info.get('short_name', f'Player {player_id}'),
                    'number': player_info.get('number', ''),
                    'role': player_info.get('player_role', {}).get('acronym', ''),
                    'team': 'home' if player_info.get('team_id') == metadata['home_team']['id'] else 'away',
                    'source': 'SkillCorner Open Data',
                    'data': [],
                })
                if player.get('x') is not None and player.get('y') is not None:
                    track['data'].append([round((frame['frame'] - start_frame) / 10, 1), round(player['x'] + 52, 2), round(player['y'] + 34, 2), None, bool(player['is_detected'])])
    if len(frames) != 261:
        raise ValueError(f'Expected 261 SkillCorner frames; received {len(frames)}.')
    ball = {'id': 'ball', 'name': 'Ball', 'number': '', 'role': 'BALL', 'team': 'ball', 'source': 'SkillCorner Open Data', 'data': []}
    for frame in frames:
        sample = frame['ball_data']
        if sample.get('x') is not None and sample.get('y') is not None:
            ball['data'].append([round((frame['frame'] - start_frame) / 10, 1), round(sample['x'] + 52, 2), round(sample['y'] + 34, 2), None, bool(sample.get('is_detected'))])
    tracks['ball'] = ball
    for track in tracks.values():
        for index in range(1, len(track['data'])):
            previous, current = track['data'][index - 1], track['data'][index]
            interval = current[0] - previous[0]
            if 0 < interval <= 0.15:
                current[3] = round(((current[1] - previous[1]) ** 2 + (current[2] - previous[2]) ** 2) ** 0.5 / interval, 2)
    dynamic_events = []
    with paths['dynamic_events'].open(encoding='utf-8-sig', newline='') as source:
        for event in csv.DictReader(source):
            frame = int(event['frame_start'] or 0)
            if not start_frame <= frame <= end_frame or event['event_type'] in {'player_possession', 'team_possession'}:
                continue
            x = float(event['x_start']) + 52 if event['x_start'] not in {'', None} else None
            y = float(event['y_start']) + 34 if event['y_start'] not in {'', None} else None
            dynamic_events.append({'t': round((frame - start_frame) / 10, 1), 'type': event['event_subtype'] or event['event_type'], 'x': x, 'y': y, 'player': event['player_name'] or ''})
    dynamic_events.sort(key=lambda item: item['t'])
    period = str(frames[0].get('period', '1'))
    period_label = {'1': '1st half', '2': '2nd half', '3': 'extra time'}.get(period, period)
    data = {
        'schemaVersion': TRACKING_SCHEMA,
        'coordinateSystem': {'units': 'metres', 'origin': 'top-left', 'xAxis': 'towards the right touchline when viewed from above', 'yAxis': 'towards the far touchline', 'pitch': [104, 68]},
        'match': f"{metadata['home_team']['name']} vs {metadata['away_team']['name']}",
        'homeTeam': metadata['home_team']['name'], 'awayTeam': metadata['away_team']['name'],
        'score': f"{metadata['home_team_score']}–{metadata['away_team_score']}",
        'date': metadata['date_time'][:10], 'period': period_label,
        'kickoff': 'First half · 00:10–00:36', 'duration': 26, 'fps': 10,
        'source': 'SkillCorner Open Data · broadcast-derived tracking', 'license': 'MIT',
        'pitch': [104, 68], 'tracks': list(tracks.values()), 'events': dynamic_events,
        'visibilityFlag': 'is_detected', 'matchId': SKILLCORNER_MATCH,
    }
    validate_match(data)
    if sum(track['team'] == 'home' for track in data['tracks']) != 11 or sum(track['team'] == 'away' for track in data['tracks']) != 11:
        raise ValueError('SkillCorner team-to-roster mapping does not produce 11 players on each side.')
    if any(track['name'].startswith('Player ') for track in data['tracks']):
        raise ValueError('SkillCorner player IDs did not resolve to match roster identities.')
    if not any(sample[4] is True for track in data['tracks'] for sample in track['data']) or not any(sample[4] is False for track in data['tracks'] for sample in track['data']):
        raise ValueError('SkillCorner observed/extrapolated source flags are missing.')
    return data


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    article, dfl_paths = download_dfl()
    skillcorner_paths = download_skillcorner()
    dfl = import_dfl(dfl_paths)
    skillcorner = import_skillcorner(skillcorner_paths)
    write_js(ROOT / 'match-data.js', 'MATCH_DATA', dfl)
    write_js(ROOT / 'skillcorner-data.js', 'SKILLCORNER_DATA', skillcorner)
    manifest = {
        'schemaVersion': TRACKING_SCHEMA,
        'dfl': {'doi': article['doi'], 'version': article['version'], 'license': 'CC BY 4.0', 'files': {key: {'name': DFL_FILES[key]['name'], 'size': DFL_FILES[key]['size'], 'md5': DFL_FILES[key]['md5']} for key in DFL_FILES}},
        'skillcorner': {'repository': 'https://github.com/SkillCorner/opendata', 'commit': SKILLCORNER_COMMIT, 'matchId': SKILLCORNER_MATCH, 'license': 'MIT', 'files': SKILLCORNER_FILES},
        'outputs': {'dfl': {'path': 'match-data.js', 'tracks': len(dfl['tracks']), 'events': len(dfl['events'])}, 'skillcorner': {'path': 'skillcorner-data.js', 'tracks': len(skillcorner['tracks']), 'events': len(skillcorner['events'])}},
    }
    manifest_path = ROOT / 'data' / 'sample_manifest.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f"Built DFL and SkillCorner replay samples. Verified source checksums; manifest: {manifest_path}")


if __name__ == '__main__':
    main()
