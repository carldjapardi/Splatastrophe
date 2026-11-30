import { expect, it } from 'vitest';
import { createBreakableAssembly, GROUND_ID } from '../src/physics';

it('applies gravity to a free body after its supporting joint breaks', async () => {
  const assembly = await createBreakableAssembly({
    gravity: [0, 0, -4],
    density: 600,
    friction: 0.9,
    restitution: 0.05,
    linearDamping: 0.05,
    angularDamping: 0.2,
    fixedTimestep: 1 / 120,
    groundHalfExtents: [4, 4, 0.25],
    bodies: [
      { id: 'base', halfExtents: [0.25, 0.25, 0.15], position: [0, 0, 0.15] },
      { id: 'block', halfExtents: [0.15, 0.15, 0.15], position: [0, 0, 0.8] },
    ],
    joints: [
      {
        id: 'base:ground',
        bodyA: 'base',
        bodyB: GROUND_ID,
        anchorA: [0, 0, -0.15],
        anchorB: [0, 0, 0.25],
        breakSeparation: 0.2,
        breakAngle: 0.5,
      },
      {
        id: 'block:base',
        bodyA: 'block',
        bodyB: 'base',
        // Shared world anchor at the top of the base (0, 0, 0.3).
        anchorA: [0, 0, -0.5],
        anchorB: [0, 0, 0.15],
        breakSeparation: 0.2,
        breakAngle: 0.5,
      },
    ],
  });

  for (let i = 0; i < 60; i++) assembly.step(1 / 120);
  expect(Math.abs(assembly.getBody('block').position[2] - 0.8)).toBeLessThan(0.05);

  assembly.breakJoint('block:base');
  for (let i = 0; i < 180; i++) assembly.step(1 / 120);
  expect(assembly.getBody('block').position[2]).toBeLessThan(0.55);
  expect(assembly.getBody('base').position[2]).toBeGreaterThan(0.1);
  assembly.dispose();
});
