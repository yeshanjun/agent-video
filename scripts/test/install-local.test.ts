/**
 * scripts/install-local.sh against a temporary HOME, with a stub in place of
 * the built binary: what it may change in the config of other tools.
 */

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

const INSTALLER = join(import.meta.dir, '../install-local.sh')

let home: string
beforeEach(() => {
	home = mkdtempSync(join(tmpdir(), 'install-local-'))
	script('stub', 'exit 0')
	// No real `pi` or `claude` of this machine may run.
	script('claude', 'if [ "$2" = get ]; then echo "  Command: custom-server"; else echo "$@" >> "$HOME/claude-calls"; fi')
	script('pi', 'echo "$@" >> "$HOME/pi-calls"')
})
afterEach(() => rmSync(home, { recursive: true }))

function put(rel: string, content: string): string {
	const path = join(home, rel)
	mkdirSync(dirname(path), { recursive: true })
	writeFileSync(path, content)
	return path
}

function script(name: string, body: string): void {
	chmodSync(put(`stubs/${name}`, `#!/bin/sh\n${body}\n`), 0o755)
}

const read = (rel: string): string => readFileSync(join(home, rel), 'utf8')

function install(...args: string[]): string {
	const run = Bun.spawnSync(
		['bash', INSTALLER, '--yes', '--no-yt-dlp', '--binary', join(home, 'stubs/stub'), ...args],
		{ env: { HOME: home, TMPDIR: home, PATH: `${home}/stubs:/usr/bin:/bin` } },
	)
	const output = run.stdout.toString() + run.stderr.toString()
	expect(run.exitCode, output).toBe(0)
	return output
}

const CUSTOM = '{"mcpServers":{"video":{"command":"custom-server"}}}'

test('leaves other tools alone when nobody asked for them', () => {
	put('.cursor/mcp.json', CUSTOM)
	mkdirSync(join(home, '.codex'))
	mkdirSync(join(home, '.claude'))
	install()
	expect(existsSync(join(home, '.local/bin/agent-video'))).toBe(true)
	expect(read('.cursor/mcp.json')).toBe(CUSTOM)
	for (const path of ['.codex/config.toml', '.codex/skills', '.claude/skills', 'claude-calls', 'pi-calls']) {
		expect(existsSync(join(home, path)), path).toBe(false)
	}
})

test('keeps and reports entries of the same name that run another command', () => {
	const kept = {
		'.cursor/mcp.json': CUSTOM,
		'.config/Claude/claude_desktop_config.json': CUSTOM,
		'.codex/config.toml': '[mcp_servers."video"]\ncommand = "custom-server"\n',
		'.codex/skills/agent-video/SKILL.md': 'npx -y @agent-video/cli watch\n',
		'.pi/agent/settings.json': '{"packages":["npm:@agent-video/pi"]}',
	}
	for (const [path, content] of Object.entries(kept)) put(path, content)
	const output = install('--integrate')
	for (const [path, content] of Object.entries(kept)) {
		expect(read(path), path).toBe(content)
		if (path !== '.codex/skills/agent-video/SKILL.md') expect(output).toContain(path)
	}
	expect(output.match(/kept/g)).toHaveLength(6)
	expect(existsSync(join(home, 'claude-calls'))).toBe(false)
	expect(existsSync(join(home, 'pi-calls'))).toBe(false)
})

test('points every new entry at the installed binary, and again on a second run', () => {
	mkdirSync(join(home, '.cursor'))
	mkdirSync(join(home, '.codex'))
	script('claude', 'if [ "$2" = get ]; then exit 1; fi; echo "$@" >> "$HOME/claude-calls"')
	const bin = join(home, '.local/bin/agent-video')
	install('--integrate')
	const first = read('.codex/config.toml')
	expect(install('--integrate')).not.toContain('kept')
	expect(read('.codex/config.toml')).toBe(first)
	expect(first).toContain(`command = "${bin}"`)
	expect(JSON.parse(read('.cursor/mcp.json'))).toEqual({
		mcpServers: { video: { command: bin, args: ['mcp'] } },
	})
	expect(read('claude-calls')).toContain(`mcp add video -- ${bin} mcp`)
	expect(read('pi-calls')).toContain('install')
	for (const tool of ['.codex', '.claude', '.pi/agent']) {
		const skill = read(`${tool}/skills/agent-video/SKILL.md`)
		expect(skill).not.toContain('npx')
		expect(skill).toContain(`\n${bin} watch video.mp4 -o out/`)
		expect(skill).toContain(`"command": "${bin}", "args": ["mcp"]`)
	}
})
