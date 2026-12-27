/** scripts/gen-surfaces.ts on a copy of its inputs with a changed schema. */

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const ROOT = join(import.meta.dir, '../..')
const SKILLS = ['surfaces/skill/agent-video/SKILL.md', 'surfaces/codex/skills/agent-video/SKILL.md']

let copy: string
beforeEach(() => {
	copy = mkdtempSync(join(tmpdir(), 'gen-surfaces-'))
	for (const input of ['scripts/gen-surfaces.ts', 'packages/harness/package.json', 'surfaces/video.schema.json']) {
		cpSync(join(ROOT, input), join(copy, input))
	}
})
afterEach(() => rmSync(copy, { recursive: true }))

const read = (rel: string): string => readFileSync(join(copy, rel), 'utf8')

function addProperty(name: string, property: unknown): void {
	const schema = JSON.parse(read('surfaces/video.schema.json'))
	schema.inputSchema.properties[name] = property
	writeFileSync(join(copy, 'surfaces/video.schema.json'), JSON.stringify(schema))
}

function generate(...args: string[]) {
	const run = Bun.spawnSync([process.execPath, join(copy, 'scripts/gen-surfaces.ts'), ...args])
	return { code: run.exitCode, stderr: run.stderr.toString() }
}

test('a new property reaches both skills and keeps its type and its limits in the pi schema', () => {
	addProperty('max_edge', { type: 'integer', minimum: 64, description: 'Longest edge.' })
	addProperty('scale', { anyOf: [{ type: 'integer' }, { type: 'boolean' }], description: 'Scale.' })
	expect(generate().code).toBe(0)
	for (const skill of SKILLS) {
		expect(read(skill)).toContain('- `max_edge` — Longest edge.\n')
		expect(read(skill)).toContain('- `source` — ')
	}
	const pi = read('surfaces/pi/lib/schema.ts')
	expect(pi).toContain('max_edge: Type.Optional(Type.Integer({ minimum: 64, description: "Longest edge." })),')
	expect(pi).toContain('scale: Type.Optional(Type.Union([Type.Integer(), Type.Boolean()], { description: "Scale." })),')
})

test('names that are no identifier still give a pi schema that loads', async () => {
	addProperty('max-edge', { type: 'integer', 'x-unit': 'px', description: 'Longest edge.' })
	expect(generate().code).toBe(0)
	for (const [name, source] of Object.entries({
		'@earendil-works/pi-ai': 'export const StringEnum = (values, options) => ({ values, ...options })',
		typebox:
			'export const Type = new Proxy({}, { get: (_, kind) => (...args) => (kind === "Optional" ? args[0] : { kind, args }) })',
	})) {
		const dir = join(copy, 'node_modules', name)
		mkdirSync(dir, { recursive: true })
		writeFileSync(join(dir, 'package.json'), JSON.stringify({ name, main: 'index.js', type: 'module' }))
		writeFileSync(join(dir, 'index.js'), source)
	}
	const { PARAMETERS } = await import(join(copy, 'surfaces/pi/lib/schema.ts'))
	const [properties] = PARAMETERS.args
	expect(properties['max-edge']).toEqual({
		kind: 'Integer',
		args: [{ 'x-unit': 'px', description: 'Longest edge.' }],
	})
	expect(Object.keys(properties)).toEqual(
		Object.keys(JSON.parse(read('surfaces/video.schema.json')).inputSchema.properties),
	)
})

test.each([
	{ type: 'array', items: { type: 'string' }, description: 'Many.' },
	{ type: 'integer', enum: [1, 2], description: 'One of two.' },
	{ anyOf: [{ type: 'string' }, { type: 'null' }], description: 'Maybe.' },
	{ $ref: '#/other', description: 'Elsewhere.' },
	{ type: 'string' },
])('an unknown shape stops the run with the name of the property: %j', (property) => {
	addProperty('odd_one', property)
	const { code, stderr } = generate()
	expect(code).not.toBe(0)
	expect(stderr).toContain('schema property odd_one')
	expect(existsSync(join(copy, SKILLS[0]!))).toBe(false)
})

test('--check names a stale file and writes nothing', () => {
	generate()
	expect(generate('--check')).toEqual({ code: 0, stderr: '' })
	const stale = read(SKILLS[1]!) + 'edited by hand\n'
	writeFileSync(join(copy, SKILLS[1]!), stale)
	const { code, stderr } = generate('--check')
	expect(code).toBe(1)
	expect(stderr).toContain(`${SKILLS[1]} is stale`)
	expect(stderr).not.toContain(SKILLS[0]!)
	expect(read(SKILLS[1]!)).toBe(stale)
})
