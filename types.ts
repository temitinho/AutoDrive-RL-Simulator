
export interface Point {
  x: number;
  y: number;
}

export interface Velocity {
  x: number;
  y: number;
}

export interface SensorReading {
  distance: number;
  type: 'obstacle' | 'reward' | 'wall' | null;
}

export interface AgentConfig {
  speed: number;
  turnSpeed: number;
  sensorCount: number;
  sensorLength: number;
  sensorSpread: number;
}

export interface ObstacleConfig {
  speed: number;
  size: number;
}

export interface TrainingStats {
  reward: number;
  episodes: number;
  rewardsCollected: number;
  collisions: number;
  accuracy: number;
}

export type Action = 'LEFT' | 'RIGHT' | 'FORWARD';
