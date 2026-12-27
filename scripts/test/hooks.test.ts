/** The hooks in .githooks: what they say when something other than the code is wrong. */

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const HOOKS = join(import.meta.dir, '../../.githooks')

let dir: string
beforeEach(() => {
	dir = mkdtempSync(join(tmpdir(), 'hooks-'))
	mkdirSync(join(dir, 'bin'))
	stub('git', `echo '${dir}'`)
})
afterEach(() => rmSync(dir, { recursive: true }))

function stub(name: string, body: string): void {
	writeFileSync(join(dir, 'bin', name), `#!/bin/sh\n${body}\n`)
	chmodSync(join(dir, 'bin', name), 0o755)
}

function hook(name: string) {
	// Only the stubs are on PATH: the cargo of this machine must not run.
	const run = Bun.spawnSync(['/bin/bash', join(HOOKS, name)], { env: { PATH: join(dir, 'bin') } })
	return { code: run.exitCode, stderr: run.stderr.toString() }
}

test.each(['pre-commit', 'pre-push'])('%s says that cargo is missing', (name) => {
	const { code, stderr } = hook(name)
	expect(code).toBe(1)
	expect(stderr).toContain('cargo is not on PATH')
	expect(stderr).not.toMatch(/doc link|not formatted/)
})

test('pre-commit tells unformatted code from a rustfmt that cannot run', () => {
	stub('cargo', 'echo "error: rustfmt is not installed" >&2; exit 1')
	expect(hook('pre-commit').stderr).toMatch(/rustfmt is not installed\n.*could not run/)
	stub('cargo', 'echo "Diff in lib.rs"; exit 1')
	expect(hook('pre-commit').stderr).toContain('not formatted')
	stub('cargo', 'exit 0')
	expect(hook('pre-commit')).toEqual({ code: 0, stderr: '' })
})
