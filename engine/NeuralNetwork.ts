
export class NeuralNetwork {
  levels: Level[];

  constructor(neuronCounts: number[]) {
    this.levels = [];
    for (let i = 0; i < neuronCounts.length - 1; i++) {
      this.levels.push(new Level(neuronCounts[i], neuronCounts[i + 1]));
    }
  }

  static feedForward(givenInputs: number[], network: NeuralNetwork): number[] {
    let outputs = Level.feedForward(givenInputs, network.levels[0]);
    for (let i = 1; i < network.levels.length; i++) {
      outputs = Level.feedForward(outputs, network.levels[i]);
    }
    return outputs;
  }

  static mutate(network: NeuralNetwork, amount: number = 1): void {
    network.levels.forEach(level => {
      for (let i = 0; i < level.biases.length; i++) {
        level.biases[i] = lerp(level.biases[i], Math.random() * 2 - 1, amount);
      }
      for (let i = 0; i < level.weights.length; i++) {
        for (let j = 0; j < level.weights[i].length; j++) {
          level.weights[i][j] = lerp(level.weights[i][j], Math.random() * 2 - 1, amount);
        }
      }
    });
  }

  static clone(network: NeuralNetwork): NeuralNetwork {
    const counts = [network.levels[0].inputs.length, ...network.levels.map(l => l.outputs.length)];
    const newNetwork = new NeuralNetwork(counts);
    for (let i = 0; i < network.levels.length; i++) {
      newNetwork.levels[i].biases = [...network.levels[i].biases];
      newNetwork.levels[i].weights = network.levels[i].weights.map(row => [...row]);
    }
    return newNetwork;
  }

  serialize(): any {
    return {
      levels: this.levels.map(l => ({
        inputs: new Array(l.inputs.length).fill(0),
        outputs: new Array(l.outputs.length).fill(0),
        biases: [...l.biases],
        weights: l.weights.map(row => [...row])
      }))
    };
  }

  static deserialize(data: any): NeuralNetwork {
    const counts = [data.levels[0].inputs.length, ...data.levels.map((l: any) => l.outputs.length)];
    const network = new NeuralNetwork(counts);
    for (let i = 0; i < network.levels.length; i++) {
      network.levels[i].biases = [...data.levels[i].biases];
      network.levels[i].weights = data.levels[i].weights.map((row: any) => [...row]);
    }
    return network;
  }
}

class Level {
  inputs: number[];
  outputs: number[];
  biases: number[];
  weights: number[][];

  constructor(inputCount: number, outputCount: number) {
    this.inputs = new Array(inputCount);
    this.outputs = new Array(outputCount);
    this.biases = new Array(outputCount);
    this.weights = [];

    for (let i = 0; i < inputCount; i++) {
      this.weights[i] = new Array(outputCount);
    }

    Level.randomize(this);
  }

  static randomize(level: Level) {
    for (let i = 0; i < level.inputs.length; i++) {
      for (let j = 0; j < level.outputs.length; j++) {
        level.weights[i][j] = Math.random() * 2 - 1;
      }
    }

    for (let i = 0; i < level.biases.length; i++) {
      level.biases[i] = Math.random() * 2 - 1;
    }
  }

  static feedForward(givenInputs: number[], level: Level): number[] {
    for (let i = 0; i < level.inputs.length; i++) {
      level.inputs[i] = givenInputs[i];
    }

    for (let i = 0; i < level.outputs.length; i++) {
      let sum = 0;
      for (let j = 0; j < level.inputs.length; j++) {
        sum += level.inputs[j] * level.weights[j][i];
      }

      if (sum > level.biases[i]) {
        level.outputs[i] = 1;
      } else {
        level.outputs[i] = 0;
      }
    }

    return level.outputs;
  }
}

function lerp(A: number, B: number, t: number): number {
  return A + (B - A) * t;
}
