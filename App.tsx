
import React, { useEffect, useRef, useState, useMemo } from 'react';
import { Play, Pause, RotateCcw, Download, Upload, Activity, Target, Zap, Cpu, TrendingUp, Info, Eye, Code, Users, ShieldAlert, FlaskConical, GraduationCap, Layers, Network } from 'lucide-react';
import { Simulation, AgentInstance } from './engine/Simulator';
import { NeuralNetwork } from './engine/NeuralNetwork';
import { TrainingStats } from './types';

const AGENT_CONFIG = {
  speed: 3,
  turnSpeed: 0.08,
  sensorCount: 7,
  sensorLength: 200,
  sensorSpread: Math.PI / 1.5,
};

const OBSTACLE_CONFIG = {
  speed: 1.5,
  size: 35,
};

const POPULATION_SIZE = 50;

// Component to visualize the Neural Network weights and biases
const NeuralVisualizer = ({ network }: { network: NeuralNetwork | null }) => {
  if (!network) return <div className="h-48 flex items-center justify-center text-slate-500 italic text-xs">Aguardando inicialização...</div>;

  const canvasWidth = 320;
  const canvasHeight = 240;
  const margin = 30;

  const layers = useMemo(() => {
    const counts = [network.levels[0].inputs.length, ...network.levels.map(l => l.outputs.length)];
    const spacingX = (canvasWidth - margin * 2) / (counts.length - 1);
    
    return counts.map((count, i) => {
      const spacingY = (canvasHeight - margin * 2) / (count - 1 || 1);
      return Array.from({ length: count }, (_, j) => ({
        x: margin + i * spacingX,
        y: count === 1 ? canvasHeight / 2 : margin + j * spacingY
      }));
    });
  }, [network]);

  return (
    <div className="relative bg-slate-950 rounded-xl border border-slate-800 p-2 overflow-hidden shadow-inner">
      <svg width={canvasWidth} height={canvasHeight} className="mx-auto">
        {network.levels.map((level, lIdx) => (
          <g key={`layer-${lIdx}`}>
            {level.weights.map((row, iIdx) => (
              row.map((weight, oIdx) => {
                const start = layers[lIdx][iIdx];
                const end = layers[lIdx + 1][oIdx];
                const opacity = Math.abs(weight);
                const color = weight > 0 ? '#22d3ee' : '#f87171';
                return (
                  <line
                    key={`w-${lIdx}-${iIdx}-${oIdx}`}
                    x1={start.x} y1={start.y}
                    x2={end.x} y2={end.y}
                    stroke={color}
                    strokeWidth={opacity * 2}
                    strokeOpacity={opacity * 0.5}
                  />
                );
              })
            ))}
          </g>
        ))}

        {layers.map((layer, lIdx) => (
          <g key={`neurons-${lIdx}`}>
            {layer.map((neuron, nIdx) => {
              const bias = lIdx > 0 ? network.levels[lIdx - 1].biases[nIdx] : 0;
              const intensity = lIdx === 0 ? 0.5 : (bias + 1) / 2;
              return (
                <circle
                  key={`n-${lIdx}-${nIdx}`}
                  cx={neuron.x} cy={neuron.y}
                  r={4}
                  fill={lIdx === 0 ? '#64748b' : (bias > 0 ? '#22d3ee' : '#f87171')}
                  fillOpacity={0.8 + intensity * 0.2}
                  className="transition-all duration-500"
                />
              );
            })}
          </g>
        ))}
      </svg>
      <div className="absolute bottom-2 left-2 flex gap-4 text-[8px] uppercase tracking-tighter font-bold text-slate-500">
        <span>Inputs</span>
        <span className="ml-14">Hidden</span>
        <span className="ml-16">Actions</span>
      </div>
    </div>
  );
};

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isTestMode, setIsTestMode] = useState(false);
  const [showRawData, setShowRawData] = useState(false);
  const [simulation, setSimulation] = useState<Simulation | null>(null);
  const [stats, setStats] = useState<TrainingStats>({
    reward: 0,
    episodes: 0,
    rewardsCollected: 0,
    collisions: 0,
    accuracy: 0,
  });
  const [bestBrain, setBestBrain] = useState<NeuralNetwork | null>(null);
  const [maxReward, setMaxReward] = useState(-Infinity);
  
  const [agentSpeed, setAgentSpeed] = useState(AGENT_CONFIG.speed);
  const [obsSpeed, setObsSpeed] = useState(OBSTACLE_CONFIG.speed);

  useEffect(() => {
    const sim = new Simulation(700, 500, { ...AGENT_CONFIG, speed: agentSpeed }, { ...OBSTACLE_CONFIG, speed: obsSpeed }, POPULATION_SIZE);
    setSimulation(sim);
  }, []);

  useEffect(() => {
    if (simulation) {
      simulation.agentConfig.speed = agentSpeed;
      simulation.obstacleConfig.speed = obsSpeed;
    }
  }, [agentSpeed, obsSpeed, simulation]);

  // Handle switching modes
  const handleToggleMode = () => {
    const nextMode = !isTestMode;
    setIsTestMode(nextMode);
    if (simulation) {
      const brainToUse = bestBrain || simulation.agents[0].brain;
      simulation.reset(brainToUse, nextMode ? 1 : POPULATION_SIZE);
    }
  };

  useEffect(() => {
    if (!isRunning || !simulation) return;

    let frameId: number;
    const loop = () => {
      simulation.update();

      const allDead = simulation.agents.every(a => !a.alive);
      const allRewardsCaptured = simulation.rewards.every(r => !r.active);

      if (allDead || allRewardsCaptured) {
        if (allRewardsCaptured) {
          simulation.agents.forEach(a => {
            if (a.alive) a.totalReward += 100;
          });
        }

        const generationBest = simulation.agents.reduce((prev, current) => (prev.totalReward > current.totalReward) ? prev : current);
        
        if (!isTestMode) {
          setStats(prev => ({
            ...prev,
            episodes: prev.episodes + 1,
            reward: generationBest.totalReward,
            rewardsCollected: prev.rewardsCollected + simulation.rewards.filter(r => !r.active).length,
            collisions: prev.collisions + (allRewardsCaptured ? simulation.agents.filter(a => !a.alive).length : simulation.agents.length),
          }));

          if (generationBest.totalReward > maxReward) {
            setMaxReward(generationBest.totalReward);
            setBestBrain(NeuralNetwork.clone(generationBest.brain));
          }
        }

        const brainToInherit = isTestMode ? (bestBrain || generationBest.brain) : (bestBrain ? NeuralNetwork.clone(bestBrain) : generationBest.brain);
        simulation.reset(brainToInherit, isTestMode ? 1 : POPULATION_SIZE);
      }

      draw();
      frameId = requestAnimationFrame(loop);
    };

    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      ctx.strokeStyle = '#1e293b';
      ctx.lineWidth = 1;
      for(let x=0; x<canvas.width; x+=50) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke();
      }
      for(let y=0; y<canvas.height; y+=50) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke();
      }

      simulation.rewards.forEach(r => {
        if (!r.active) return;
        ctx.beginPath();
        ctx.arc(r.x, r.y, 8, 0, Math.PI * 2);
        ctx.fillStyle = '#10b98122';
        ctx.fill();
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 2;
        ctx.stroke();
      });

      simulation.obstacles.forEach(obs => {
        ctx.fillStyle = '#f59e0b';
        ctx.fillRect(obs.x, obs.y, obs.size, obs.size);
        ctx.beginPath();
        ctx.moveTo(obs.x + obs.size/2, obs.y + obs.size/2);
        ctx.lineTo(obs.x + obs.size/2 + obs.vx * 15, obs.y + obs.size/2 + obs.vy * 15);
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 3;
        ctx.stroke();
      });

      const leader = simulation.agents.reduce((prev, curr) => (curr.alive && curr.totalReward > prev.totalReward) ? curr : prev, simulation.agents[0]);

      simulation.agents.forEach(agent => {
        if (!agent.alive) return;
        const isLeader = agent === leader;

        if (isLeader) {
          agent.sensors.forEach((s, i) => {
            const angle = lerp(
              simulation.agentConfig.sensorSpread / 2,
              -simulation.agentConfig.sensorSpread / 2,
              simulation.agentConfig.sensorCount === 1 ? 0.5 : i / (simulation.agentConfig.sensorCount - 1)
            ) + agent.angle;

            ctx.beginPath();
            ctx.moveTo(agent.x, agent.y);
            ctx.lineTo(
              agent.x + Math.cos(angle) * simulation.agentConfig.sensorLength * s.distance,
              agent.y + Math.sin(angle) * simulation.agentConfig.sensorLength * s.distance
            );
            ctx.strokeStyle = (s.type === 'obstacle' || s.type === 'wall') ? '#ef4444' : s.type === 'reward' ? '#10b981' : '#64748b';
            ctx.lineWidth = 1;
            ctx.setLineDash([5, 5]);
            ctx.stroke();
            ctx.setLineDash([]);
          });
        }

        ctx.save();
        ctx.translate(agent.x, agent.y);
        ctx.rotate(agent.angle);
        ctx.fillStyle = isLeader ? '#3b82f6' : 'rgba(59, 130, 246, 0.2)';
        if (isLeader) {
          ctx.shadowBlur = 10;
          ctx.shadowColor = '#3b82f6';
        }
        ctx.fillRect(-agent.width/2, -agent.height/2, agent.width, agent.height);
        ctx.restore();
      });

      ctx.fillStyle = 'white';
      ctx.font = '14px Inter';
      const activeCount = simulation.agents.filter(a => a.alive).length;
      const rewardsLeft = simulation.rewards.filter(r => r.active).length;
      const modeLabel = isTestMode ? "MODO TESTE (1 Agente)" : `POPULAÇÃO: ${activeCount}/${POPULATION_SIZE}`;
      ctx.fillText(`${modeLabel} | Recompensas: ${rewardsLeft} | Pontos: ${Math.round(leader.totalReward)}`, 20, 30);
    };

    frameId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frameId);
  }, [isRunning, simulation, bestBrain, maxReward, isTestMode]);

  const handleToggleTraining = () => setIsRunning(!isRunning);
  
  const handleReset = () => {
    simulation?.reset(bestBrain || undefined, isTestMode ? 1 : POPULATION_SIZE);
    setStats({ reward: 0, episodes: 0, rewardsCollected: 0, collisions: 0, accuracy: 0 });
    if (!isTestMode) setMaxReward(-Infinity);
  };

  const handleDownload = () => {
    const brainToSave = bestBrain || simulation?.agents[0].brain;
    if (!brainToSave) return;
    
    const serialized = brainToSave.serialize();
    const blob = new Blob([JSON.stringify(serialized, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `agent_brain_gen_${stats.episodes}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file || !simulation) return;

    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const json = JSON.parse(e.target?.result as string);
        const newBrain = NeuralNetwork.deserialize(json);
        setBestBrain(newBrain);
        setMaxReward(0); 
        simulation.reset(newBrain, isTestMode ? 1 : POPULATION_SIZE);
        setIsRunning(false); 
      } catch (err) {
        console.error("Error parsing brain file:", err);
        alert("Falha ao carregar o arquivo do cérebro.");
      }
    };
    reader.readAsText(file);
    event.target.value = "";
  };

  return (
    <div className="flex h-screen w-full bg-[#0b0e14] overflow-hidden">
      <aside className="w-64 border-r border-slate-800 bg-[#0d1117] flex flex-col p-4">
        <div className="flex items-center gap-3 mb-8 px-2">
          <div className="bg-blue-600 p-2 rounded-lg">
            <Zap className="text-white w-5 h-5 fill-white" />
          </div>
          <div>
            <h1 className="font-bold text-lg tracking-tight">AutoDrive RL</h1>
            <p className="text-[10px] text-slate-500 uppercase tracking-widest font-semibold">Intelligence Panel</p>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto space-y-4 px-1">
          {/* Neural Architecture Card */}
          <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-4 space-y-4">
            <h2 className="text-[10px] text-slate-500 uppercase font-bold flex items-center gap-2">
              <Network size={12} className="text-blue-500" /> Arquitetura Neural
            </h2>
            <div className="space-y-3">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Entradas:</span>
                <span className="text-blue-400 font-mono font-bold">10</span>
              </div>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Camadas Ocultas:</span>
                <span className="text-blue-400 font-mono font-bold">1 (20n)</span>
              </div>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Saídas:</span>
                <span className="text-blue-400 font-mono font-bold">3 (L, S, R)</span>
              </div>
              <div className="flex items-center justify-between text-[11px] pt-1 border-t border-slate-800/50">
                <span className="text-slate-400">Otimizador:</span>
                <span className="text-amber-500 font-bold uppercase text-[9px]">Parallel GA</span>
              </div>
            </div>
            <p className="text-[9px] text-slate-600 italic leading-tight">
              Processamento em tempo real de 7 sensores + radar de proximidade.
            </p>
          </div>

          <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-4 space-y-4">
            <h2 className="text-[10px] text-slate-500 uppercase font-bold flex items-center gap-2">
              <Info size={12} className="text-blue-500" /> Status do Cérebro
            </h2>
            
            <div className="space-y-4">
              <div className="flex gap-3">
                <div className="mt-1 bg-blue-500/10 p-1.5 rounded-md h-fit">
                  {isTestMode ? <FlaskConical size={14} className="text-amber-400" /> : <Users size={14} className="text-blue-400" />}
                </div>
                <div className="flex-1">
                  <p className="text-[11px] font-bold text-slate-300">{isTestMode ? "Avaliação Única" : "Modo Paralelo"}</p>
                  <p className="text-[10px] text-slate-500 leading-tight">
                    {isTestMode ? "Executando 1 agente com o melhor cérebro sem mutações." : `Explorando ${POPULATION_SIZE} variantes simultaneamente.`}
                  </p>
                </div>
              </div>

              <div className="flex gap-3">
                <div className="mt-1 bg-amber-500/10 p-1.5 rounded-md h-fit">
                  <TrendingUp size={14} className="text-amber-400" />
                </div>
                <div className="flex-1">
                  <p className="text-[11px] font-bold text-slate-300">Auto-Pass Level</p>
                  <p className="text-[10px] text-slate-500 leading-tight">Avanço automático ativado.</p>
                </div>
              </div>

              <div className="flex gap-3">
                <div className="mt-1 bg-red-500/10 p-1.5 rounded-md h-fit">
                  <ShieldAlert size={14} className="text-red-400" />
                </div>
                <div className="flex-1">
                  <p className="text-[11px] font-bold text-slate-300">Restrição Anti-Spin</p>
                  <p className="text-[10px] text-slate-500 leading-tight">Penalidade ativa para loops.</p>
                </div>
              </div>

              <div className="flex gap-3">
                <div className="mt-1 bg-emerald-500/10 p-1.5 rounded-md h-fit">
                  <Zap size={14} className="text-emerald-400" />
                </div>
                <div className="flex-1">
                  <p className="text-[11px] font-bold text-slate-300">Recorde Histórico</p>
                  <p className="text-[10px] text-emerald-500 font-mono font-bold">
                    {maxReward === -Infinity ? "0" : Math.round(maxReward)} pts
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="mt-auto space-y-4 pt-4 border-t border-slate-800">
          <p className="text-[10px] text-slate-500 uppercase font-bold px-2">Pesos e Parâmetros</p>
          <input 
            type="file" 
            ref={fileInputRef} 
            className="hidden" 
            accept=".json" 
            onChange={handleUpload} 
          />
          <button 
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-3 w-full px-4 py-2 text-sm text-slate-300 hover:bg-slate-800 rounded-lg transition-colors"
          >
            <Upload size={16} /> Importar Cérebro
          </button>
          <button 
            onClick={handleDownload}
            className="flex items-center gap-3 w-full px-4 py-2 text-sm text-slate-300 hover:bg-slate-800 rounded-lg transition-colors"
          >
            <Download size={16} /> Exportar Cérebro
          </button>
        </div>

        <button 
          onClick={handleToggleTraining}
          className={`mt-6 w-full py-3 rounded-xl font-bold flex items-center justify-center gap-2 transition-all ${
            isRunning ? 'bg-amber-500 hover:bg-amber-600' : 'bg-emerald-500 hover:bg-emerald-600'
          } text-slate-900 shadow-lg shadow-emerald-500/10`}
        >
          {isRunning ? <Pause size={20} fill="currentColor" /> : <Play size={20} fill="currentColor" />}
          {isRunning ? (isTestMode ? 'Pausar Teste' : 'Pausar Treino') : (isTestMode ? 'Iniciar Teste' : 'Iniciar Treino')}
        </button>
      </aside>

      <main className="flex-1 flex flex-col p-6 overflow-y-auto">
        <header className="flex items-center justify-between mb-8 px-2">
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-400">{isTestMode ? 'Estado:' : 'Geração Atual:'}</span>
              <span className={`text-xs font-bold font-mono ${isTestMode ? 'text-amber-500' : 'text-blue-400'}`}>
                {isTestMode ? 'TESTE INDIVIDUAL' : `#${stats.episodes}`}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <div className="text-right">
              <p className="text-[10px] text-slate-500 uppercase font-bold">Modo de IA</p>
              <p className={`text-xs font-mono font-bold ${isTestMode ? 'text-amber-400' : 'text-emerald-400'}`}>
                {isTestMode ? 'EVALUATION (No Mutations)' : 'NEUROEVOLUTION (Parallel GA)'}
              </p>
            </div>
          </div>
        </header>

        <div className="flex flex-col lg:flex-row gap-8">
          <div className="flex-1 relative bg-slate-900/40 rounded-3xl border border-slate-800 p-8 flex items-center justify-center min-h-[500px]">
            <canvas 
              ref={canvasRef} 
              width={700} 
              height={500} 
              className="rounded-xl border border-slate-700 shadow-2xl"
            />
          </div>

          <div className="w-full lg:w-96 space-y-6">
            <div className="bg-[#161b22] rounded-3xl border border-slate-800 p-6">
              <div className="flex items-center justify-between mb-6">
                <div className="flex items-center gap-3">
                  <div className="bg-blue-500/10 p-2 rounded-lg">
                    <Zap className="text-blue-500 w-5 h-5" />
                  </div>
                  <h2 className="font-bold text-lg">Configurações Neurais</h2>
                </div>
                <button 
                  onClick={() => setShowRawData(!showRawData)}
                  className={`p-2 rounded-lg transition-colors ${showRawData ? 'bg-blue-600 text-white' : 'bg-slate-800 text-slate-400'}`}
                >
                  {showRawData ? <Code size={16} /> : <Eye size={16} />}
                </button>
              </div>
              
              {showRawData ? (
                <div className="h-[240px] overflow-y-auto bg-slate-950 p-3 rounded-xl border border-slate-800 font-mono text-[10px] text-blue-400">
                  <pre>{JSON.stringify(bestBrain?.serialize() || simulation?.agents[0].brain.serialize(), null, 2)}</pre>
                </div>
              ) : (
                <NeuralVisualizer network={bestBrain || simulation?.agents[0].brain || null} />
              )}

              <div className="mt-6 pt-6 border-t border-slate-800 space-y-6">
                {/* Mode toggle inside neural settings as requested */}
                <div className="space-y-3">
                  <div className="flex justify-between text-xs font-bold uppercase tracking-wider text-slate-500">
                    <span>Modo de Operação</span>
                  </div>
                  <div className="flex bg-slate-950 p-1 rounded-lg border border-slate-800">
                    <button 
                      onClick={handleToggleMode}
                      className={`flex-1 flex items-center justify-center gap-2 py-2 text-[11px] font-bold rounded-md transition-all ${!isTestMode ? 'bg-blue-600 text-white shadow-lg' : 'text-slate-500 hover:text-slate-300'}`}
                    >
                      <Users size={12} /> Treino
                    </button>
                    <button 
                      onClick={handleToggleMode}
                      className={`flex-1 flex items-center justify-center gap-2 py-2 text-[11px] font-bold rounded-md transition-all ${isTestMode ? 'bg-amber-500 text-slate-900 shadow-lg' : 'text-slate-500 hover:text-slate-300'}`}
                    >
                      <FlaskConical size={12} /> Teste
                    </button>
                  </div>
                </div>

                <div className="space-y-3">
                  <div className="flex justify-between text-xs font-bold uppercase tracking-wider text-slate-500">
                    <span>Velocidade Agente</span>
                    <span>{agentSpeed}x</span>
                  </div>
                  <input 
                    type="range" min="1" max="10" step="0.5" value={agentSpeed} 
                    onChange={(e) => setAgentSpeed(parseFloat(e.target.value))}
                    className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-blue-500"
                  />
                </div>
                
                <div className="space-y-3">
                  <div className="flex justify-between text-xs font-bold uppercase tracking-wider text-slate-500">
                    <span>Velocidade Obstáculos</span>
                    <span>{obsSpeed}x</span>
                  </div>
                  <input 
                    type="range" min="0.5" max="5" step="0.5" value={obsSpeed} 
                    onChange={(e) => setObsSpeed(parseFloat(e.target.value))}
                    className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-amber-500"
                  />
                </div>
              </div>

              <button 
                onClick={handleReset}
                className="mt-8 w-full py-3 bg-slate-800 hover:bg-slate-700 rounded-xl text-slate-300 font-bold transition-colors flex items-center justify-center gap-2"
              >
                <RotateCcw size={18} /> Reiniciar Simulação
              </button>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <StatCard label={isTestMode ? "Fase Teste" : "Gerações"} value={stats.episodes.toString()} icon={<Target size={14} className="text-blue-400"/>} />
              <StatCard label="Indivíduos" value={isTestMode ? "1" : (stats.episodes * POPULATION_SIZE).toString()} icon={<Activity size={14} className="text-red-400"/>} />
              <StatCard label="Recompensas" value={stats.rewardsCollected.toString()} icon={<Target size={14} className="text-emerald-400"/>} />
              <StatCard label="Fitness" value={maxReward === -Infinity ? "0" : Math.round(maxReward).toString()} icon={<Zap size={14} className="text-amber-400"/>} />
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

function StatCard({ label, value, icon }: { label: string, value: string, icon: React.ReactNode }) {
  return (
    <div className="bg-[#161b22] border border-slate-800 rounded-2xl p-4">
      <div className="flex items-center gap-2 mb-2">
        {icon}
        <span className="text-[10px] text-slate-500 uppercase font-bold tracking-wider">{label}</span>
      </div>
      <p className="text-xl font-bold text-white font-mono">{value}</p>
    </div>
  );
}

function lerp(A: number, B: number, t: number): number {
  return A + (B - A) * t;
}
