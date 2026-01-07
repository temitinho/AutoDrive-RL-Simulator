
import { Point, Velocity, SensorReading, AgentConfig, ObstacleConfig, Action } from '../types';
import { NeuralNetwork } from './NeuralNetwork';

export interface AgentInstance {
  x: number;
  y: number;
  angle: number;
  speed: number;
  width: number;
  height: number;
  sensors: SensorReading[];
  brain: NeuralNetwork;
  totalReward: number;
  alive: boolean;
  angularStreak: number; // Tracks cumulative rotation to penalize spinning
}

export class Simulation {
  width: number;
  height: number;
  agents: AgentInstance[];
  obstacles: Array<{ x: number; y: number; vx: number; vy: number; size: number }>;
  rewards: Array<{ x: number; y: number; active: boolean }>;
  
  agentConfig: AgentConfig;
  obstacleConfig: ObstacleConfig;
  populationCount: number;

  constructor(width: number, height: number, agentConfig: AgentConfig, obstacleConfig: ObstacleConfig, populationCount: number = 50) {
    this.width = width;
    this.height = height;
    this.agentConfig = agentConfig;
    this.obstacleConfig = obstacleConfig;
    this.populationCount = populationCount;
    
    this.obstacles = this.initObstacles();
    this.rewards = this.initRewards(40); 
    this.agents = this.initAgents(populationCount);
  }

  initAgents(count: number, baseBrain?: NeuralNetwork): AgentInstance[] {
    const agents: AgentInstance[] = [];
    for (let i = 0; i < count; i++) {
      // Elitism: The first agent (i=0) is an exact clone. 
      // Others are mutated variants if baseBrain is provided.
      // Hidden layer increased to 20 neurons per user request.
      const brain = baseBrain ? NeuralNetwork.clone(baseBrain) : new NeuralNetwork([10, 20, 3]);
      if (baseBrain && i > 0) {
        NeuralNetwork.mutate(brain, 0.1); 
      }
      agents.push({
        x: this.width / 2,
        y: this.height * 0.8,
        angle: -Math.PI / 2,
        speed: 0,
        width: 30,
        height: 20,
        sensors: [],
        brain: brain,
        totalReward: 0,
        alive: true,
        angularStreak: 0
      });
    }
    return agents;
  }

  initObstacles() {
    const obs = [];
    obs.push({
      x: this.width * 0.25,
      y: this.height * 0.2,
      vx: (Math.random() > 0.5 ? 1 : -1) * this.obstacleConfig.speed,
      vy: (Math.random() > 0.5 ? 1 : -1) * this.obstacleConfig.speed,
      size: this.obstacleConfig.size
    });
    obs.push({
      x: this.width * 0.75,
      y: this.height * 0.2,
      vx: (Math.random() > 0.5 ? 1 : -1) * this.obstacleConfig.speed,
      vy: (Math.random() > 0.5 ? 1 : -1) * this.obstacleConfig.speed,
      size: this.obstacleConfig.size
    });
    return obs;
  }

  initRewards(count: number) {
    const rewards = [];
    for (let i = 0; i < count; i++) {
      rewards.push({
        x: Math.random() * (this.width - 40) + 20,
        y: Math.random() * (this.height - 40) + 20,
        active: true
      });
    }
    return rewards;
  }

  update() {
    // Update Obstacles
    this.obstacles.forEach(obs => {
      obs.x += obs.vx;
      obs.y += obs.vy;
      if (obs.x < 0 || obs.x > this.width - obs.size) obs.vx *= -1;
      if (obs.y < 0 || obs.y > this.height - obs.size) obs.vy *= -1;
    });

    // Update Agents
    this.agents.forEach(agent => {
      if (!agent.alive) return;

      agent.sensors = this.castSensors(agent);

      const sensorInputs = agent.sensors.map(s => {
        const val = 1 - s.distance;
        if (s.type === 'obstacle' || s.type === 'wall') return val;
        if (s.type === 'reward') return -val;
        return 0;
      });

      const radar = this.getNearestRewardRadar(agent);
      const inputs = [...sensorInputs, agent.speed / this.agentConfig.speed, radar.x, radar.y];
      const outputs = NeuralNetwork.feedForward(inputs, agent.brain);

      // Handle movement and rotation tracking
      let turnDirection = 0;
      if (outputs[0]) turnDirection -= 1; // Left
      if (outputs[2]) turnDirection += 1; // Right
      
      if (turnDirection !== 0) {
        const turnAmount = turnDirection * this.agentConfig.turnSpeed;
        agent.angle += turnAmount;
        if (Math.sign(agent.angularStreak) !== Math.sign(turnDirection) && agent.angularStreak !== 0) {
           agent.angularStreak = 0; 
        }
        agent.angularStreak += turnAmount;
      } else {
        agent.angularStreak *= 0.95;
      }

      if (Math.abs(agent.angularStreak) > Math.PI * 4) {
        agent.totalReward -= 0.5; 
        if (Math.abs(agent.angularStreak) > Math.PI * 6) {
          agent.alive = false; 
          agent.totalReward -= 50; 
        }
      }
      
      agent.speed = this.agentConfig.speed;
      agent.x += Math.cos(agent.angle) * agent.speed;
      agent.y += Math.sin(agent.angle) * agent.speed;

      this.checkAgentCollisions(agent);
      agent.totalReward += 0.01;
    });
  }

  getNearestRewardRadar(agent: AgentInstance) {
    let nearestDist = Infinity;
    let nearest = { x: 0, y: 0 };
    this.rewards.filter(r => r.active).forEach(r => {
      const dx = r.x - agent.x;
      const dy = r.y - agent.y;
      const dist = Math.sqrt(dx*dx + dy*dy);
      if (dist < nearestDist) {
        nearestDist = dist;
        nearest = { x: dx / 400, y: dy / 400 };
      }
    });
    return nearest;
  }

  castSensors(agent: AgentInstance): SensorReading[] {
    const readings: SensorReading[] = [];
    for (let i = 0; i < this.agentConfig.sensorCount; i++) {
      const sensorAngle = lerp(
        this.agentConfig.sensorSpread / 2,
        -this.agentConfig.sensorSpread / 2,
        this.agentConfig.sensorCount === 1 ? 0.5 : i / (this.agentConfig.sensorCount - 1)
      ) + agent.angle;

      const start = { x: agent.x, y: agent.y };
      const end = {
        x: agent.x + Math.cos(sensorAngle) * this.agentConfig.sensorLength,
        y: agent.y + Math.sin(sensorAngle) * this.agentConfig.sensorLength
      };

      let minTouch: { x: number; y: number; dist: number; type: 'obstacle' | 'reward' | 'wall' | null } | null = null;

      const wallTouch = this.getWallTouch(start, end);
      if (wallTouch) minTouch = { ...wallTouch, type: 'wall' };

      this.obstacles.forEach(obs => {
        const touch = this.getRectTouch(start, end, obs.x, obs.y, obs.size, obs.size);
        if (touch && (!minTouch || touch.dist < minTouch.dist)) {
          minTouch = { ...touch, type: 'obstacle' };
        }
      });

      this.rewards.filter(r => r.active).forEach(r => {
        const touch = this.getCircleTouch(start, end, r.x, r.y, 10);
        if (touch && (!minTouch || touch.dist < minTouch.dist)) {
          minTouch = { ...touch, type: 'reward' };
        }
      });

      if (minTouch) {
        readings.push({ distance: minTouch.dist / this.agentConfig.sensorLength, type: minTouch.type });
      } else {
        readings.push({ distance: 1.0, type: null });
      }
    }
    return readings;
  }

  getWallTouch(start: Point, end: Point) {
    const t1 = this.getIntersection(start, end, { x: 0, y: 0 }, { x: this.width, y: 0 });
    const t2 = this.getIntersection(start, end, { x: this.width, y: 0 }, { x: this.width, y: this.height });
    const t3 = this.getIntersection(start, end, { x: this.width, y: this.height }, { x: 0, y: this.height });
    const t4 = this.getIntersection(start, end, { x: 0, y: this.height }, { x: 0, y: 0 });
    
    const touches = [t1, t2, t3, t4].filter((t): t is { x: number; y: number; offset: number } => t !== null);
    if (touches.length === 0) return null;
    
    let closest = touches[0];
    for (let i = 1; i < touches.length; i++) {
        if (touches[i].offset < closest.offset) closest = touches[i];
    }

    return { 
      x: closest.x, 
      y: closest.y, 
      offset: closest.offset, 
      dist: closest.offset * this.agentConfig.sensorLength 
    };
  }

  getIntersection(A: Point, B: Point, C: Point, D: Point) {
    const tTop = (D.x - C.x) * (A.y - C.y) - (D.y - C.y) * (A.x - C.x);
    const uTop = (C.y - A.y) * (A.x - B.x) - (C.x - A.x) * (A.y - B.y);
    const bottom = (D.y - C.y) * (B.x - A.x) - (D.x - C.x) * (B.y - A.y);

    if (bottom !== 0) {
      const t = tTop / bottom;
      const u = uTop / bottom;
      if (t >= 0 && t <= 1 && u >= 0 && u <= 1) {
        return {
          x: lerp(A.x, B.x, t),
          y: lerp(A.y, B.y, t),
          offset: t
        };
      }
    }
    return null;
  }

  getRectTouch(start: Point, end: Point, rx: number, ry: number, rw: number, rh: number) {
    const t1 = this.getIntersection(start, end, { x: rx, y: ry }, { x: rx + rw, y: ry });
    const t2 = this.getIntersection(start, end, { x: rx + rw, y: ry }, { x: rx + rw, y: ry + rh });
    const t3 = this.getIntersection(start, end, { x: rx + rw, y: ry + rh }, { x: rx, y: ry + rh });
    const t4 = this.getIntersection(start, end, { x: rx, y: ry + rh }, { x: rx, y: ry });
    
    const touches = [t1, t2, t3, t4].filter((t): t is { x: number; y: number; offset: number } => t !== null);
    if (touches.length === 0) return null;
    
    let closest = touches[0];
    for (let i = 1; i < touches.length; i++) {
        if (touches[i].offset < closest.offset) closest = touches[i];
    }

    return { 
      x: closest.x, 
      y: closest.y, 
      offset: closest.offset, 
      dist: closest.offset * this.agentConfig.sensorLength 
    };
  }

  getCircleTouch(start: Point, end: Point, cx: number, cy: number, radius: number) {
    const d = { x: end.x - start.x, y: end.y - start.y };
    const f = { x: start.x - cx, y: start.y - cy };
    const a = d.x * d.x + d.y * d.y;
    const b = 2 * (f.x * d.x + f.y * d.y);
    const c = (f.x * f.x + f.y * f.y) - radius * radius;
    let discriminant = b * b - 4 * a * c;
    if (discriminant >= 0) {
      discriminant = Math.sqrt(discriminant);
      const t1 = (-b - discriminant) / (2 * a);
      if (t1 >= 0 && t1 <= 1) {
        return { 
          x: lerp(start.x, end.x, t1),
          y: lerp(start.y, end.y, t1),
          dist: t1 * this.agentConfig.sensorLength, 
          offset: t1 
        };
      }
    }
    return null;
  }

  checkAgentCollisions(agent: AgentInstance) {
    const halfW = agent.width / 2;
    const halfH = agent.height / 2;
    
    if (agent.x - halfW < 0 || agent.x + halfW > this.width || 
        agent.y - halfH < 0 || agent.y + halfH > this.height) {
      agent.alive = false;
      agent.totalReward -= 10;
    }

    this.obstacles.forEach(obs => {
      const dx = agent.x - (obs.x + obs.size / 2);
      const dy = agent.y - (obs.y + obs.size / 2);
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (dist < (agent.width / 2 + obs.size / 2)) {
        agent.alive = false;
        agent.totalReward -= 5;
      }
    });

    this.rewards.filter(r => r.active).forEach(r => {
      const dx = agent.x - r.x;
      const dy = agent.y - r.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (dist < 20) {
        r.active = false;
        agent.totalReward += 10;
      }
    });
  }

  reset(bestBrain?: NeuralNetwork, populationOverride?: number) {
    const count = populationOverride !== undefined ? populationOverride : this.populationCount;
    this.agents = this.initAgents(count, bestBrain);
    this.obstacles = this.initObstacles();
    this.rewards = this.initRewards(40); 
  }
}

function lerp(A: number, B: number, t: number): number {
  return A + (B - A) * t;
}
