/** scripts/check-release.sh on a copy of the files it reads, with a stub cargo. */

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { chmodSync, cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

const ROOT = join(import.meta.dir, '../..')
const { version } = await Bun.file(join(ROOT, 'packages/harness/package.json')).json()

let copy: string
beforeEach(() => {
	copy = mkdtempSync(join(tmpdir(), 'check-release-'))
	for (const input of [
		...['scripts/check-release.sh', 'scripts/gen-surfaces.ts', 'surfaces', '.agents', 'packages'],
		...['Cargo.toml', 'Cargo.lock', 'bun.lock'],
	]) {
		cpSync(join(ROOT, input), join(copy, input), { recursive: true })
	}
	mkdirSync(join(copy, 'stubs'))
	cargo('echo "test result: ok. 1 passed; 0 failed"')
})
afterEach(() => rmSync(copy, { recursive: true }))

function cargo(body: string): void {
	const path = join(copy, 'stubs/cargo')
	writeFileSync(path, `#!/bin/sh\n${body}\n`)
	chmodSync(path, 0o755)
}

function edit(rel: string, from: string, to: string): void {
	const text = readFileSync(join(copy, rel), 'utf8')
	expect(text).toContain(from)
	writeFileSync(join(copy, rel), text.replace(from, to))
}

function check(...args: string[]) {
	const run = Bun.spawnSync(['bash', join(copy, 'scripts/check-release.sh'), ...args], {
		env: { PATH: `${copy}/stubs:${dirname(process.execPath)}:/usr/bin:/bin` },
	})
	return { code: run.exitCode, stderr: run.stderr.toString() }
}

test('passes with and without the matching tag', () => {
	expect(check()).toEqual({ code: 0, stderr: '' })
	expect(check(`v${version}`)).toEqual({ code: 0, stderr: '' })
})

test('names every version that differs', () => {
	edit('packages/harness/package.json', `"version": "${version}"`, '"version": "9.9.9"')
	edit('surfaces/pi/package.json', `"@agent-video/cli": "${version}"`, '"@agent-video/cli": "9.9.8"')
	const { code, stderr } = check('v9.9.7')
	expect(code).toBe(1)
	expect(stderr).toContain('packages/harness/package.json has version 9.9.9')
	expect(stderr).toContain('@agent-video/cli in surfaces/pi/package.json has version 9.9.8')
	expect(stderr).toContain('the tag v9.9.7 has version 9.9.7')
})

test('stops on a stale schema, a missing schema test and a stale generated file', () => {
	cargo('echo "schema is stale"; exit 101')
	expect(check()).toEqual({ code: 1, stderr: 'schema is stale\n' })
	cargo('echo "test result: ok. 0 passed; 0 failed"')
	expect(check().code).toBe(1)
	cargo('echo "test result: ok. 1 passed; 0 failed"')
	edit('surfaces/pi/lib/schema.ts', 'Type.Optional', 'Type.Required')
	const { code, stderr } = check()
	expect(code).toBe(1)
	expect(stderr).toContain('surfaces/pi/lib/schema.ts is stale')
})
