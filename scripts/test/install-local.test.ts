/**
 * scripts/install-local.sh against a temporary HOME, with stubs in place of
 * the built binary and of every other program that it could find: what it may
 * change of the user's files.
 */

import { afterEach, beforeEach, expect, test } from 'bun:test'
import {
	chmodSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	readlinkSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

const INSTALLER = join(import.meta.dir, '../install-local.sh')
/** `mcp get` and `mcp add` of claude and codex, as far as the installer sees them. */
const REGISTRY = (missing: string) =>
	`list="$HOME/calls/\${0##*/}"
	if [ "$2" = add ]; then echo "$@" >> "$list"; while [ $# -gt 2 ]; do shift; done; echo "$1" > "$list.video"
	elif [ -e "$list.video" ]; then echo "  command: $(cat "$list.video")"
	else echo "${missing}" >&2; exit 1; fi`

class Home {
	readonly dir = mkdtempSync(join(tmpdir(), 'install-local-'))

	constructor() {
		mkdirSync(join(this.dir, 'calls'))
		for (const tool of ['.cursor', '.codex', '.claude', '.pi', '.config/Claude']) this.mkdir(tool)
		this.script('stub', 'exit 0')
		this.script('claude', REGISTRY('No MCP server named video. Run claude mcp add to add one.'))
		this.script('codex', REGISTRY("Error: No MCP server named 'video' found."))
		this.script('pi', 'echo "$@" >> "$HOME/calls/pi"')
	}

	path = (rel: string): string => join(this.dir, rel)
	has = (rel: string): boolean => existsSync(this.path(rel))
	read = (rel: string): string => readFileSync(this.path(rel), 'utf8')
	mkdir = (rel: string) => mkdirSync(this.path(rel), { recursive: true })
	remove = () => rmSync(this.dir, { recursive: true })

	put(rel: string, content: string): void {
		this.mkdir(dirname(rel))
		writeFileSync(this.path(rel), content)
	}

	link(rel: string, target: string): void {
		this.mkdir(dirname(rel))
		symlinkSync(this.path(target), this.path(rel))
	}

	script(name: string, body: string): void {
		this.put(`stubs/${name}`, `#!/bin/sh\n${body}\n`)
		chmodSync(this.path(`stubs/${name}`), 0o755)
	}

	/** A checkout that has a static build and nothing else. */
	staticBuild(): string {
		this.put('repo/scripts/install-local.sh', readFileSync(INSTALLER, 'utf8'))
		this.put('repo/target/static/agent-video', '#!/bin/sh\necho "$@" >> "$HOME/calls/agent-video"\n')
		chmodSync(this.path('repo/target/static/agent-video'), 0o755)
		return this.path('repo/scripts/install-local.sh')
	}

	installer = [INSTALLER, '--binary', this.path('stubs/stub')]
	command = (...args: string[]) => ['bash', ...this.installer, ...args]
	env = () => ({ HOME: this.dir, TMPDIR: tmpdir(), PATH: `${this.dir}/stubs:/usr/bin:/bin` })

	/** Run without a person to ask. */
	async run(...args: string[]) {
		const run = Bun.spawn(this.command('--yes', ...args), { env: this.env(), stdout: 'pipe', stderr: 'pipe' })
		const [out, err] = await Promise.all([run.stdout.text(), run.stderr.text()])
		return { code: await run.exited, output: out + err }
	}

	/** Run on a terminal, with an answer for each prompt. */
	async answer(reply: (prompt: string) => string, ...args: string[]): Promise<string> {
		let output = ''
		let seen = 0
		const run = Bun.spawn(this.command(...args), {
			env: this.env(),
			terminal: {
				data(terminal, bytes) {
					output += new TextDecoder().decode(bytes)
					const prompt = /[^\n]*\[(y\/N|Y\/n)\] $/.exec(output.slice(seen))
					if (!prompt) return
					seen = output.length
					terminal.write(reply(prompt[0]))
				},
			},
		})
		await run.exited
		return output
	}

	/** Every file, directory and link below `rel`, with what tells a change. */
	tree(rel = '.', found = new Map<string, string>()): Map<string, string> {
		for (const name of readdirSync(this.path(rel))) {
			const path = join(rel, name)
			const stat = lstatSync(this.path(path))
			if (stat.isDirectory()) {
				found.set(path, 'directory')
				this.tree(path, found)
			} else if (stat.isSymbolicLink()) found.set(path, `link to ${readlinkSync(this.path(path))}`)
			else found.set(path, `file ${stat.ino} ${stat.mode} ${this.read(path)}`)
		}
		return found
	}
}

let home: Home
beforeEach(() => {
	home = new Home()
})
afterEach(() => home.remove())

async function install(...args: string[]): Promise<string> {
	const { code, output } = await home.run('--no-yt-dlp', ...args)
	expect(code, output).toBe(0)
	return output
}

const BIN = '.local/bin/agent-video'
const DATA = '.local/share/agent-video'
const RECORD = `${DATA}/local-install.sha256`
const DESKTOP = '.config/Claude/claude_desktop_config.json'
const SKILLS = ['.claude/skills', '.codex/skills', '.pi/agent/skills']
const CUSTOM = '{"mcpServers":{"video":{"command":"custom-server","env":{"KEY":"s3cret"}}}}'

/** Directories that hold things of others too. The installer adds to them. */
const SHARED = ['.local', '.local/bin', '.local/share', DATA, '.pi/agent', ...SKILLS]
/** Everything else that the installer writes. */
const WRITTEN = [
	BIN,
	RECORD,
	...['', '/package.json', '/extensions', '/extensions/video.ts', '/lib', '/lib/mcp.ts', '/lib/schema.ts'].map(
		(path) => `${DATA}/pi${path}`,
	),
	...SKILLS.flatMap((skills) => [`${skills}/agent-video`, `${skills}/agent-video/SKILL.md`]),
	'.cursor/mcp.json',
	DESKTOP,
]

test('the table below names every path that an install writes', async () => {
	const before = home.tree()
	await install('--integrate')
	const written = [...home.tree().keys()].filter((path) => !before.has(path) && !path.startsWith('calls/'))
	expect(written.sort()).toEqual([...SHARED, ...WRITTEN].sort())
})

/** What a user may have at a path. */
const OWN: Record<string, (home: Home, path: string) => void> = {
	'a file': (home, path) => home.put(path, 'mine\n'),
	'a link to a file': (home, path) => home.link(path, 'user/file'),
	'a link to a directory': (home, path) => home.link(path, 'user/directory'),
	'a link to nothing': (home, path) => home.link(path, 'user/nothing'),
	'a directory': (home, path) => home.put(`${path}/file`, 'mine\n'),
}

test.each(Object.entries(OWN))(
	'%s of the user stays as it is at every path',
	async (_, put) => {
		const check = async (path: string) => {
			const home = new Home()
			try {
				home.put('user/file', 'mine\n')
				home.put('user/directory/file', 'mine\n')
				put(home, path)
				const before = home.tree()
				const user = home.tree('user')
				const run = async (round: string) => {
					const { code, output } = await home.run('--no-yt-dlp', '--integrate')
					const after = home.tree()
					for (const [entry, state] of before) {
						if (!/^(calls|stubs)/.test(entry)) expect(after.get(entry), `${path}: ${entry} after ${round}`).toBe(state)
					}
					if (!SHARED.includes(path)) expect(home.tree('user'), `${path} after ${round}`).toEqual(user)
					// Without its binary or its record it does nothing; else it goes on with the rest.
					if (path !== BIN && !RECORD.startsWith(path) && path !== '.local/bin') {
						expect(code, `${path}: ${output}`).toBe(0)
						expect(home.has(BIN)).toBe(true)
					}
				}
				await run('the first run')
				await run('a second run')
				home.script('stub', 'echo new')
				await run('an update')
				if (home.has(RECORD) && path !== RECORD && path !== BIN) expect(home.read(BIN)).toContain('echo new')
			} finally {
				home.remove()
			}
		}
		await Promise.all([...SHARED, ...WRITTEN].map(check))
	},
	60_000,
)

test('leaves other tools alone when nobody asked for them', async () => {
	const before = home.tree()
	await install()
	const added = [...home.tree().keys()].filter((path) => !before.has(path))
	expect(added.sort()).toEqual(['.local', '.local/bin', '.local/share', BIN, DATA, RECORD].sort())
})

test('end of input is no answer, at every prompt', async () => {
	for (const tool of ['uv', 'pipx', 'brew']) home.script(tool, `echo ${tool} >> "$HOME/calls/yt-dlp"`)
	expect(await home.answer(() => '\x04')).toContain('aborted')
	expect(home.has('.local')).toBe(false)

	const before = home.tree()
	const prompts: string[] = []
	const output = await home.answer((prompt) => {
		prompts.push(prompt)
		return prompt.startsWith('Proceed') ? 'y\n' : '\x04'
	}, '--integrate')
	expect(output).toContain('Done.')
	expect(prompts.length).toBeGreaterThan(9)
	const added = [...home.tree().keys()].filter((path) => !before.has(path))
	expect(added.sort()).toEqual(['.local', '.local/bin', '.local/share', BIN, DATA, RECORD].sort())
})

test('points every new entry at the installed binary, and again on a second run', async () => {
	const bin = home.path(BIN)
	await install('--integrate')
	const first = home.tree()
	const output = await install('--integrate')
	expect(output).not.toMatch(/kept|not registered/)
	const second = home.tree()
	for (const tree of [first, second]) tree.delete('calls/pi') // `pi install` runs again
	expect(second).toEqual(first)
	for (const config of ['.cursor/mcp.json', DESKTOP]) {
		expect(JSON.parse(home.read(config))).toEqual({ mcpServers: { video: { command: bin, args: ['mcp'] } } })
	}
	expect(home.read('calls/claude')).toBe(`mcp add --scope user video -- ${bin} mcp\n`)
	expect(home.read('calls/codex')).toBe(`mcp add video -- ${bin} mcp\n`)
	expect(home.read('calls/pi')).toContain(`install ${home.path(DATA)}/pi\n`)
	expect(home.read(`${DATA}/pi/extensions/video.ts`)).toContain(
		`const override = process.env["AGENT_VIDEO_BIN"] || "${bin}";`,
	)
	for (const skills of SKILLS) {
		const skill = home.read(`${skills}/agent-video/SKILL.md`)
		expect(skill).not.toContain('npx')
		expect(skill).toContain(`\n${bin} watch video.mp4 -o out/`)
		expect(skill).toContain(`"command": "${bin}", "args": ["mcp"]`)
	}
})

test('a server that claude has for one directory only is added for every directory', async () => {
	home.script(
		'claude',
		`case "$2 $PWD" in
			"add "*) echo "$@" >> "$HOME/calls/claude" ;;
			"get ${process.cwd()}") echo "  Command: ${home.path(BIN)}" ;;
			*) echo "No MCP server named video." >&2; exit 1 ;;
		esac`,
	)
	await install('--integrate')
	expect(home.read('calls/claude')).toBe(`mcp add --scope user video -- ${home.path(BIN)} mcp\n`)
})

test('codex is asked and changed from the same directory, for a relative CODEX_HOME', async () => {
	home.script('codex', 'echo "$2 $PWD" >> "$HOME/calls/codex"; echo "No MCP server named video" >&2; [ "$2" = add ]')
	await install('--integrate')
	expect(home.read('calls/codex')).toBe(`get ${process.cwd()}\nadd ${process.cwd()}\n`)
})

test('a binary that lost its right to run gets it back', async () => {
	await install()
	chmodSync(home.path(BIN), 0o644)
	await install()
	expect(lstatSync(home.path(BIN)).mode & 0o777).toBe(0o755)
})

test('an update replaces what the record names, and not what changed since', async () => {
	await install('--integrate')
	const edited = '.codex/skills/agent-video/SKILL.md'
	home.put(edited, `${home.read(edited)}my own line, after ${home.path(BIN)}\n`)
	const kept = home.read(edited)
	home.put(`${DATA}/pi/notes.txt`, 'mine\n')

	// Another directory changes every file that names the binary.
	const output = await install('--integrate', '--bin-dir', home.path('other'))
	expect(home.read(edited)).toBe(kept)
	expect(output).toContain(`kept ${home.path(edited)}`)
	expect(home.read(`${DATA}/pi/notes.txt`)).toBe('mine\n')
	for (const path of ['.claude/skills/agent-video/SKILL.md', `${DATA}/pi/extensions/video.ts`]) {
		expect(home.read(path)).toContain(home.path('other/agent-video'))
		expect(home.read(path)).not.toContain(home.path(BIN))
	}

	home.put(BIN, 'mine now\n')
	const { code, output: refusal } = await home.run('--no-yt-dlp')
	expect(code).toBe(1)
	expect(refusal).toContain(`move or delete ${home.path(BIN)}`)
	expect(home.read(BIN)).toBe('mine now\n')
})

test('an install without a record stays, and the message says what to delete', async () => {
	await install('--integrate')
	rmSync(home.path(RECORD))
	rmSync(home.path(BIN))
	const output = await install('--integrate', '--bin-dir', home.path('other'))
	for (const path of [`${DATA}/pi`, ...SKILLS.map((skills) => `${skills}/agent-video`)]) {
		expect(output).toContain(`move or delete ${home.path(path)} `)
	}
	expect(home.read(`${DATA}/pi/extensions/video.ts`)).toContain(home.path(BIN))
})

test('an MCP server of the same name stays, and only its name and file are reported', async () => {
	home.put('.cursor/mcp.json', CUSTOM)
	home.put(DESKTOP, '{"mcpServers":{"video":null}}')
	home.put('.pi/agent/settings.json', '{"packages":["npm:@agent-video/pi"]}')
	for (const cli of ['claude', 'codex']) home.put(`calls/${cli}.video`, 'custom-server')
	const output = await install('--integrate')
	expect(home.read('.cursor/mcp.json')).toBe(CUSTOM)
	expect(home.read(DESKTOP)).toBe('{"mcpServers":{"video":null}}')
	expect(output).toContain(`the MCP server "video" in ${home.path('.cursor/mcp.json')}`)
	expect(output).toContain(home.path(DESKTOP))
	expect(output.match(/kept/g)).toHaveLength(5)
	expect(output).not.toMatch(/custom-server|s3cret/)
	for (const call of ['claude', 'codex', 'pi']) expect(home.has(`calls/${call}`)).toBe(false)
})

test('a JSON config that is a link stays a link, and its target gets the entry', async () => {
	home.put('dotfiles/mcp.json', '{"mcpServers":{"other":{"command":"x"}},"big":1.50}')
	chmodSync(home.path('dotfiles/mcp.json'), 0o640)
	symlinkSync('../dotfiles/mcp.json', home.path('.cursor/mcp.json'))
	await install('--integrate')
	expect(readlinkSync(home.path('.cursor/mcp.json'))).toBe('../dotfiles/mcp.json')
	expect(lstatSync(home.path('dotfiles/mcp.json')).mode & 0o777).toBe(0o640)
	expect(readdirSync(home.path('dotfiles'))).toEqual(['mcp.json'])
	expect(JSON.parse(home.read('dotfiles/mcp.json'))).toEqual({
		mcpServers: { other: { command: 'x' }, video: { command: home.path(BIN), args: ['mcp'] } },
		big: 1.5,
	})
})

test.each([
	['a comment', '{ // mine\n}'],
	['a double key', '{"mcpServers":{"a":{}},"mcpServers":{"b":{}}}'],
	['nothing', ''],
	['two documents', '{} {}'],
	['a list', '{"mcpServers":[]}'],
])('a JSON config with %s stays, and the entry is printed', async (_, content) => {
	home.put('.cursor/mcp.json', content)
	const output = await install('--integrate')
	expect(home.read('.cursor/mcp.json')).toBe(content)
	expect(readdirSync(home.path('.cursor'))).toEqual(['mcp.json'])
	expect(output).toContain(`"video": { "command": "${home.path(BIN)}", "args": ["mcp"] }`)
})

test('codex without a clear answer, or without its command, gets the entry printed', async () => {
	home.script('codex', 'echo "$2" >> "$HOME/calls/codex"; echo "Error: failed to load configuration" >&2; exit 1')
	const entry = `[mcp_servers.video]\ncommand = "${home.path(BIN)}"\nargs = ["mcp"]\n`
	expect(await install('--integrate')).toContain(entry)
	expect(home.read('calls/codex')).toBe('get\n')
	rmSync(home.path('stubs/codex'))
	expect(await install('--integrate')).toContain(entry)
	expect(home.has('.codex/config.toml')).toBe(false)
})

test('a refused yt-dlp install does not go on to a manager that would overwrite it', async () => {
	home.script('uv', '[ "$2" != dir ] || { echo "$HOME/tools"; exit; }; echo uv >> "$HOME/calls/yt-dlp"; exit 2')
	for (const tool of ['pipx', 'brew', 'pip3', 'pip']) home.script(tool, `echo ${tool} >> "$HOME/calls/yt-dlp"`)
	expect((await home.run('--yt-dlp')).output).toContain('could not install yt-dlp')
	expect(home.read('calls/yt-dlp')).toBe('uv\n')
	home.link('tools/yt-dlp', 'user/nothing')
	await home.run('--yt-dlp')
	expect(home.read('calls/yt-dlp')).toBe('uv\n')
})

test('a static build is installed without a word about local recognition', async () => {
	home.installer = [home.staticBuild(), '--static', '--no-build']
	const output = await home.answer(() => 'y\n', '--no-yt-dlp', '--no-integrate')
	expect(output).toContain('Done.')
	expect(output).not.toMatch(/weights|install-asr/)
	expect(home.has(BIN)).toBe(true)
	expect(home.has('calls/agent-video')).toBe(false)
})

test('a static build refuses the weights before anything is written', async () => {
	home.installer = [home.staticBuild(), '--static', '--no-build']
	const before = home.tree()
	const { code, output } = await home.run('--asr')
	expect(code).toBe(1)
	expect(output).toContain('no local recognition')
	expect(home.tree()).toEqual(before)
})

test('with --binary, the build mode does not decide about the weights', async () => {
	home.script('stub', 'echo "$@" >> "$HOME/calls/agent-video"')
	expect(await install('--static')).toContain('install-asr')
	await install('--static', '--asr')
	expect(home.read('calls/agent-video')).toBe('install-asr\n')
})
