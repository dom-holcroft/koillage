import {
    ANGULAR_DAMPING,
    BASE_JOINT_SPACING,
    BASE_MAX_FORCE,
    BASE_MAX_SPEED,
    BASE_MIN_SPEED,
    BOUNDARY_PADDING_BASE,
    BURST_DURATION_MAX_FRAMES,
    BURST_DURATION_MIN_FRAMES,
    CARP_TAIL_BEAT_RAD_PER_FRAME,
    COAST_DRAG,
    COAST_DURATION_MAX_FRAMES,
    COAST_DURATION_MIN_FRAMES,
    MAX_ANGULAR_SPEED,
    SPINE_JOINT_COUNT,
    SPINE_MAX_ANGLE_MAX,
    SPINE_MAX_ANGLE_MIN,
    SWIM_BURST_AMPLITUDE,
    SWIM_WAVE_SPATIAL_STEP,
    TURN_ANGULAR_DAMPING
} from "./constants";
import { clamp, wrapAngle } from "./math";
import { sampleClosedTour } from "./tours";
import type { FieldGrid, FishConfig, FishSeed } from "./types";

export const GPU_TEXELS_PER_FISH = 10;
export const GPU_FLOATS_PER_FISH = GPU_TEXELS_PER_FISH * 4;

const INV_MAX_RGB_DIST_SQ = 1.0 / 3.0;
const MAX_NEIGHBORS_CHECKED = 14;
const CELL_NEIGHBOR_DX = [0, 1, -1, 0, 0, 1, -1, 1, -1] as const;
const CELL_NEIGHBOR_DY = [0, 0, 0, 1, -1, 1, 1, -1, -1] as const;
const COS_WAVE_STEP = Math.cos(SWIM_WAVE_SPATIAL_STEP);
const SIN_WAVE_STEP = Math.sin(SWIM_WAVE_SPATIAL_STEP);

export class School {
    public count = 0;

    private maxScale = 1.0;
    private jointX = new Float32Array(0);
    private jointY = new Float32Array(0);
    private headAngles = new Float32Array(0);
    private mid1Angles = new Float32Array(0);
    private mid2Angles = new Float32Array(0);
    private tailAngles = new Float32Array(0);
    private cosMaxAngles = new Float32Array(SPINE_JOINT_COUNT);
    private sinMaxAngles = new Float32Array(SPINE_JOINT_COUNT);
    private rearWaveWeight = new Float32Array(SPINE_JOINT_COUNT);

    private velocityX = new Float32Array(0);
    private velocityY = new Float32Array(0);
    private speeds = new Float32Array(0);
    private angularVelocity = new Float32Array(0);
    private desiredDirX = new Float32Array(0);
    private desiredDirY = new Float32Array(0);

    private tourIndex = new Int32Array(0);
    private tourOffset = new Float32Array(0);
    private tourSegment = new Int32Array(0);
    private tourDirection = new Int8Array(0);
    private regionId = new Int32Array(0);
    private homeX = new Float32Array(0);
    private homeY = new Float32Array(0);
    private laneOffset = new Float32Array(0);
    private weavePhase = new Float32Array(0);
    private catchupBoost = new Float32Array(0);

    private bodyColorR = new Float32Array(0);
    private bodyColorG = new Float32Array(0);
    private bodyColorB = new Float32Array(0);
    private finColorR = new Float32Array(0);
    private finColorG = new Float32Array(0);
    private finColorB = new Float32Array(0);
    private spotCoverage = new Float32Array(0);

    private scales = new Float32Array(0);
    private isForeground = new Uint8Array(0);
    private patternOffsetX = new Float32Array(0);
    private patternOffsetY = new Float32Array(0);
    private swimPhase = new Float32Array(0);
    private tailEnergy = new Float32Array(0);
    private burstRemaining = new Float32Array(0);
    private burstDuration = new Float32Array(0);
    private burstIntensity = new Float32Array(0);
    private coastRemaining = new Float32Array(0);

    private latencyCounter = new Int32Array(0);
    private latencyInterval = new Int32Array(0);
    private cachedGroupForceX = new Float32Array(0);
    private cachedGroupForceY = new Float32Array(0);

    private cellCounts = new Int32Array(0);
    private cellOffsets = new Int32Array(0);
    private cellCursors = new Int32Array(0);
    private sortedFishIndices = new Int32Array(0);
    private samplePoint: [number, number] = [0, 0];
    private sampleNormal: [number, number] = [0, 1];
    private steerScratch: [number, number] = [0, 0];

    constructor() {
        for (let i = 0; i < SPINE_JOINT_COUNT; i++) {
            const t = i / (SPINE_JOINT_COUNT - 1);
            const maxAngle = SPINE_MAX_ANGLE_MIN + t * (SPINE_MAX_ANGLE_MAX - SPINE_MAX_ANGLE_MIN);
            this.cosMaxAngles[i] = Math.cos(maxAngle);
            this.sinMaxAngles[i] = Math.sin(maxAngle);
            if (i > 4) {
                const rearT = (i - 4) / (SPINE_JOINT_COUNT - 5);
                this.rearWaveWeight[i] = rearT * rearT;
            }
        }
    }

    public spawn(
        seeds: FishSeed[],
        config: FishConfig,
        virtualWidth: number,
        virtualHeight: number,
        randomSpawn: boolean
    ): void {
        const count = seeds.length;
        this.count = count;
        this.maxScale = 0.2;

        this.jointX = new Float32Array(count * SPINE_JOINT_COUNT);
        this.jointY = new Float32Array(count * SPINE_JOINT_COUNT);
        this.headAngles = new Float32Array(count);
        this.mid1Angles = new Float32Array(count);
        this.mid2Angles = new Float32Array(count);
        this.tailAngles = new Float32Array(count);

        this.velocityX = new Float32Array(count);
        this.velocityY = new Float32Array(count);
        this.speeds = new Float32Array(count);
        this.angularVelocity = new Float32Array(count);
        this.desiredDirX = new Float32Array(count);
        this.desiredDirY = new Float32Array(count);

        this.tourIndex = new Int32Array(count);
        this.tourOffset = new Float32Array(count);
        this.tourSegment = new Int32Array(count).fill(-1);
        this.tourDirection = new Int8Array(count);
        this.regionId = new Int32Array(count);
        this.homeX = new Float32Array(count);
        this.homeY = new Float32Array(count);
        this.laneOffset = new Float32Array(count);
        this.weavePhase = new Float32Array(count);
        this.catchupBoost = new Float32Array(count);

        this.bodyColorR = new Float32Array(count);
        this.bodyColorG = new Float32Array(count);
        this.bodyColorB = new Float32Array(count);
        this.finColorR = new Float32Array(count);
        this.finColorG = new Float32Array(count);
        this.finColorB = new Float32Array(count);
        this.spotCoverage = new Float32Array(count);

        this.scales = new Float32Array(count);
        this.isForeground = new Uint8Array(count);
        this.patternOffsetX = new Float32Array(count);
        this.patternOffsetY = new Float32Array(count);
        this.swimPhase = new Float32Array(count);
        this.tailEnergy = new Float32Array(count);
        this.burstRemaining = new Float32Array(count);
        this.burstDuration = new Float32Array(count);
        this.burstIntensity = new Float32Array(count);
        this.coastRemaining = new Float32Array(count);

        this.latencyCounter = new Int32Array(count);
        this.latencyInterval = new Int32Array(count);
        this.cachedGroupForceX = new Float32Array(count);
        this.cachedGroupForceY = new Float32Array(count);
        this.sortedFishIndices = new Int32Array(count);

        const speedMult = Math.max(0.15, config.swimSpeed);
        const minSpeed = BASE_MIN_SPEED * speedMult;
        const maxSpeed = BASE_MAX_SPEED * speedMult;

        for (let i = 0; i < count; i++) {
            const seed = seeds[i];
            if (seed.scale > this.maxScale) this.maxScale = seed.scale;

            const startX = randomSpawn ? Math.random() * virtualWidth : seed.homeX;
            const startY = randomSpawn ? Math.random() * virtualHeight : seed.homeY;
            const heading = Math.random() * Math.PI * 2;
            const initialSpeed = (minSpeed + Math.random() * (maxSpeed - minSpeed)) * seed.scale;
            const spacing = BASE_JOINT_SPACING * seed.scale;

            this.tourIndex[i] = seed.tourIndex;
            this.tourOffset[i] = seed.tourOffset;
            this.tourDirection[i] = seed.tourDirection;
            this.regionId[i] = seed.regionId;
            this.homeX[i] = seed.homeX;
            this.homeY[i] = seed.homeY;
            this.laneOffset[i] = (Math.random() - 0.5) * 2.0;
            this.weavePhase[i] = Math.random() * Math.PI * 2;
            this.catchupBoost[i] = 1.0;

            this.speeds[i] = initialSpeed;
            this.angularVelocity[i] = 0;
            this.velocityX[i] = Math.cos(heading) * initialSpeed;
            this.velocityY[i] = Math.sin(heading) * initialSpeed;

            this.bodyColorR[i] = seed.bodyColor[0];
            this.bodyColorG[i] = seed.bodyColor[1];
            this.bodyColorB[i] = seed.bodyColor[2];
            this.finColorR[i] = seed.finColor[0];
            this.finColorG[i] = seed.finColor[1];
            this.finColorB[i] = seed.finColor[2];
            this.spotCoverage[i] = seed.spotCoverage;

            this.scales[i] = seed.scale;
            this.isForeground[i] = seed.isForeground ? 1 : 0;
            this.patternOffsetX[i] = Math.random() * 500;
            this.patternOffsetY[i] = Math.random() * 500;
            this.swimPhase[i] = Math.random() * Math.PI * 2;
            this.tailEnergy[i] = 0.12;
            this.burstRemaining[i] = 0;
            this.burstDuration[i] = BURST_DURATION_MIN_FRAMES;
            this.burstIntensity[i] = 0;
            this.coastRemaining[i] = Math.random() * COAST_DURATION_MAX_FRAMES;

            this.latencyInterval[i] = Math.floor(Math.random() * config.latencyInterval) + 1;
            this.latencyCounter[i] = Math.floor(Math.random() * this.latencyInterval[i]);

            const baseJoint = i * SPINE_JOINT_COUNT;
            const cosH = Math.cos(heading);
            const sinH = Math.sin(heading);
            this.headAngles[i] = heading;
            this.mid1Angles[i] = heading;
            this.mid2Angles[i] = heading;
            this.tailAngles[i] = heading;
            for (let j = 0; j < SPINE_JOINT_COUNT; j++) {
                this.jointX[baseJoint + j] = startX - cosH * spacing * j;
                this.jointY[baseJoint + j] = startY - sinH * spacing * j;
            }
        }
    }

    public step(deltaTime: number, config: FishConfig, fieldGrid: FieldGrid): void {
        if (this.count === 0) return;

        const virtualWidth = fieldGrid.virtualWidth;
        const virtualHeight = fieldGrid.virtualHeight;
        const maxVisualRange = Math.max(36, config.personalSpace * 2.1 * (0.35 + 0.65 * this.maxScale));
        const cellSize = Math.max(32, maxVisualRange);
        const gridCols = Math.ceil(virtualWidth / cellSize);
        const gridRows = Math.ceil(virtualHeight / cellSize);

        this.rebuildSpatialHash(cellSize, gridCols, gridRows);

        for (let i = 0; i < this.count; i++) {
            this.accumulateForces(i, deltaTime, config, fieldGrid, cellSize, gridCols, gridRows);
            this.integrateAndResolveSpine(i, deltaTime, config);
        }
    }

    public packGpuData(target: Float32Array): void {
        for (let i = 0; i < this.count; i++) {
            const outOffset = i * GPU_FLOATS_PER_FISH;
            const baseJoint = i * SPINE_JOINT_COUNT;

            for (let j = 0; j < SPINE_JOINT_COUNT; j++) {
                target[outOffset + j * 2] = this.jointX[baseJoint + j];
                target[outOffset + j * 2 + 1] = this.jointY[baseJoint + j];
            }

            const a0 = this.headAngles[i];
            const a6 = this.mid1Angles[i];
            const a7 = this.mid2Angles[i];
            const a11 = this.tailAngles[i];

            const headToMid1 = wrapAngle(a0 - a6);
            const headToMid2 = wrapAngle(a0 - a7);
            const headToTail = headToMid1 + wrapAngle(a6 - a11);

            target[outOffset + 24] = this.bodyColorR[i];
            target[outOffset + 25] = this.bodyColorG[i];
            target[outOffset + 26] = this.bodyColorB[i];
            target[outOffset + 27] = this.spotCoverage[i];

            target[outOffset + 28] = this.finColorR[i];
            target[outOffset + 29] = this.finColorG[i];
            target[outOffset + 30] = this.finColorB[i];
            target[outOffset + 31] = this.scales[i];

            target[outOffset + 32] = this.patternOffsetX[i];
            target[outOffset + 33] = this.patternOffsetY[i];
            target[outOffset + 34] = this.swimPhase[i];
            target[outOffset + 35] = a0;

            target[outOffset + 36] = headToMid1;
            target[outOffset + 37] = headToMid2;
            target[outOffset + 38] = headToTail;
            target[outOffset + 39] = clamp(1.0 - this.tailEnergy[i], 0, 1);
        }
    }

    private rebuildSpatialHash(cellSize: number, gridCols: number, gridRows: number): void {
        const totalCells = gridCols * gridRows;
        if (this.cellCounts.length < totalCells) {
            this.cellCounts = new Int32Array(totalCells);
            this.cellOffsets = new Int32Array(totalCells);
            this.cellCursors = new Int32Array(totalCells);
        } else {
            this.cellCounts.fill(0, 0, totalCells);
        }

        const invCellSize = 1.0 / cellSize;
        const maxCol = gridCols - 1;
        const maxRow = gridRows - 1;

        for (let i = 0; i < this.count; i++) {
            const baseJoint = i * SPINE_JOINT_COUNT;
            const cx = clamp((this.jointX[baseJoint] * invCellSize) | 0, 0, maxCol);
            const cy = clamp((this.jointY[baseJoint] * invCellSize) | 0, 0, maxRow);
            this.cellCounts[cy * gridCols + cx]++;
        }

        let runningOffset = 0;
        for (let cell = 0; cell < totalCells; cell++) {
            this.cellOffsets[cell] = runningOffset;
            this.cellCursors[cell] = runningOffset;
            runningOffset += this.cellCounts[cell];
        }

        for (let i = 0; i < this.count; i++) {
            const baseJoint = i * SPINE_JOINT_COUNT;
            const cx = clamp((this.jointX[baseJoint] * invCellSize) | 0, 0, maxCol);
            const cy = clamp((this.jointY[baseJoint] * invCellSize) | 0, 0, maxRow);
            const cellIndex = cy * gridCols + cx;
            this.sortedFishIndices[this.cellCursors[cellIndex]++] = i;
        }
    }

    private limitSteer(
        desiredX: number,
        desiredY: number,
        velX: number,
        velY: number,
        limit: number
    ): void {
        if (limit <= 0) {
            this.steerScratch[0] = 0;
            this.steerScratch[1] = 0;
            return;
        }
        const steerX = desiredX - velX;
        const steerY = desiredY - velY;
        const magSq = steerX * steerX + steerY * steerY;
        if (magSq > limit * limit && magSq > 0) {
            const invMag = limit / Math.sqrt(magSq);
            this.steerScratch[0] = steerX * invMag;
            this.steerScratch[1] = steerY * invMag;
            return;
        }
        this.steerScratch[0] = steerX;
        this.steerScratch[1] = steerY;
    }

    private accumulateForces(
        fishIndex: number,
        deltaTime: number,
        config: FishConfig,
        fieldGrid: FieldGrid,
        cellSize: number,
        gridCols: number,
        gridRows: number
    ): void {
        const baseJoint = fishIndex * SPINE_JOINT_COUNT;
        const headX = this.jointX[baseJoint];
        const headY = this.jointY[baseJoint];
        const velX = this.velocityX[fishIndex];
        const velY = this.velocityY[fishIndex];
        const scale = this.scales[fishIndex];

        let accX = 0;
        let accY = 0;

        const speedMult = Math.max(0.15, config.swimSpeed);
        const maxSpeed = BASE_MAX_SPEED * speedMult;
        const minSpeed = BASE_MIN_SPEED * speedMult;
        const maxForce = BASE_MAX_FORCE * (0.45 + 0.55 * speedMult) * (0.55 + 0.45 * scale);
        const maxSpeedScaled = maxSpeed * scale;
        const focusScalar = clamp(config.mosaicFocus / 100.0, 0, 1);
        const schoolingScalar = clamp(config.schooling / 100.0, 0, 1.5);
        const separationWeight = 2.1 + schoolingScalar * 0.3;
        const alignmentWeight = schoolingScalar * 2.1;
        const cohesionWeight = schoolingScalar * 0.78;

        const protectedRange = Math.max(10, config.personalSpace) * scale;
        const visualRange = Math.max(36, config.personalSpace * 2.1 * (0.35 + 0.65 * scale));
        const visualRangeSq = visualRange * visualRange;
        const protectedRangeSq = protectedRange * protectedRange;
        const maxProtectedSq = protectedRangeSq * (1.0 + 0.9 * focusScalar);

        const borderPadding = BOUNDARY_PADDING_BASE * scale;
        const bounceFactor = maxForce * 2.2;

        if (headX < borderPadding) {
            const depth = (borderPadding - headX) / borderPadding;
            accX += bounceFactor * depth * depth;
        } else if (headX > fieldGrid.virtualWidth - borderPadding) {
            const depth = (borderPadding - (fieldGrid.virtualWidth - headX)) / borderPadding;
            accX -= bounceFactor * depth * depth;
        }

        if (headY < borderPadding) {
            const depth = (borderPadding - headY) / borderPadding;
            accY += bounceFactor * depth * depth;
        } else if (headY > fieldGrid.virtualHeight - borderPadding) {
            const depth = (borderPadding - (fieldGrid.virtualHeight - headY)) / borderPadding;
            accY -= bounceFactor * depth * depth;
        }

        const sepFactor = 1.0 - focusScalar * 0.30;
        const alignFactor = 1.0 - focusScalar * 0.25;
        const cohesionFactor = 1.0 - focusScalar * 0.85;

        this.latencyCounter[fishIndex]++;
        const isCognitiveFrame = this.latencyCounter[fishIndex] >= this.latencyInterval[fishIndex];
        if (isCognitiveFrame) {
            this.latencyCounter[fishIndex] = 0;
        }

        const invCellSize = 1.0 / cellSize;
        const myCellX = clamp((headX * invCellSize) | 0, 0, gridCols - 1);
        const myCellY = clamp((headY * invCellSize) | 0, 0, gridRows - 1);

        const bodyR = this.bodyColorR[fishIndex];
        const bodyG = this.bodyColorG[fishIndex];
        const bodyB = this.bodyColorB[fishIndex];
        const finR = this.finColorR[fishIndex];
        const finG = this.finColorG[fishIndex];
        const finB = this.finColorB[fishIndex];
        const coverage = this.spotCoverage[fishIndex];
        const invCoverage = 1.0 - coverage;
        const affinityPower = 1 + Math.round((config.affinityStrength / 100.0) * 5.0);

        let sepX = 0;
        let sepY = 0;
        let sepCount = 0;

        let alignX = 0;
        let alignY = 0;
        let cohX = 0;
        let cohY = 0;
        let neighborWeightTotal = 0;
        let inspected = 0;

        const myIsForeground = this.isForeground[fishIndex];
        const searchRadiusSq = isCognitiveFrame ? visualRangeSq : maxProtectedSq;

        cellLoop: for (let dir = 0; dir < 9; dir++) {
            const cx = myCellX + CELL_NEIGHBOR_DX[dir];
            const cy = myCellY + CELL_NEIGHBOR_DY[dir];
            if (cx < 0 || cx >= gridCols || cy < 0 || cy >= gridRows) continue;

            const cellIndex = cy * gridCols + cx;
            const countInCell = this.cellCounts[cellIndex];
            if (countInCell === 0) continue;

            const start = this.cellOffsets[cellIndex];
            const stride = countInCell > 16 ? (countInCell >> 4) + 1 : 1;
            const phaseOffset = stride > 1 ? fishIndex % stride : 0;

            for (let k = phaseOffset; k < countInCell; k += stride) {
                const other = this.sortedFishIndices[start + k];
                if (other === fishIndex || this.isForeground[other] !== myIsForeground) continue;

                const otherBase = other * SPINE_JOINT_COUNT;
                const dx = this.jointX[otherBase] - headX;
                const dy = this.jointY[otherBase] - headY;
                const distSq = dx * dx + dy * dy;
                if (distSq <= 1e-4 || distSq >= searchRadiusSq) continue;

                const dBodyR = bodyR - this.bodyColorR[other];
                const dBodyG = bodyG - this.bodyColorG[other];
                const dBodyB = bodyB - this.bodyColorB[other];
                const bodyMatch = 1.0 - (dBodyR * dBodyR + dBodyG * dBodyG + dBodyB * dBodyB) * INV_MAX_RGB_DIST_SQ;

                const dFinR = finR - this.finColorR[other];
                const dFinG = finG - this.finColorG[other];
                const dFinB = finB - this.finColorB[other];
                const finMatch = 1.0 - (dFinR * dFinR + dFinG * dFinG + dFinB * dFinB) * INV_MAX_RGB_DIST_SQ;

                const totalMatch = clamp(bodyMatch * invCoverage + finMatch * coverage, 0, 1);
                const colorMismatch = 1.0 - totalMatch;

                const dynamicProtectedSq = protectedRangeSq * (1.0 + colorMismatch * 0.9 * focusScalar);
                if (distSq < dynamicProtectedSq) {
                    const dist = Math.sqrt(distSq);
                    const dynProtected = Math.sqrt(dynamicProtectedSq);
                    const push = 1.0 - dist / dynProtected;
                    const weight = (push * push) / dist;
                    sepX -= dx * weight;
                    sepY -= dy * weight;
                    sepCount++;
                }

                if (isCognitiveFrame) {
                    let affinity = totalMatch;
                    for (let p = 1; p < affinityPower; p++) affinity *= totalMatch;
                    if (affinity > 0.01) {
                        alignX += this.velocityX[other] * affinity;
                        alignY += this.velocityY[other] * affinity;
                        cohX += this.jointX[otherBase] * affinity;
                        cohY += this.jointY[otherBase] * affinity;
                        neighborWeightTotal += affinity;
                    }
                }

                inspected++;
                if (inspected >= MAX_NEIGHBORS_CHECKED) break cellLoop;
            }
        }

        if (sepCount > 0) {
            const sepMag = Math.hypot(sepX, sepY);
            if (sepMag > 0) {
                this.limitSteer(
                    (sepX / sepMag) * maxSpeedScaled,
                    (sepY / sepMag) * maxSpeedScaled,
                    velX,
                    velY,
                    maxForce * separationWeight * sepFactor
                );
                accX += this.steerScratch[0];
                accY += this.steerScratch[1];
            }
        }

        if (isCognitiveFrame) {
            if (neighborWeightTotal > 0) {
                let groupAccX = 0;
                let groupAccY = 0;
                alignX /= neighborWeightTotal;
                alignY /= neighborWeightTotal;
                const alignMag = Math.hypot(alignX, alignY);
                if (alignMag > 0 && alignmentWeight > 0.01) {
                    this.limitSteer(
                        (alignX / alignMag) * maxSpeedScaled,
                        (alignY / alignMag) * maxSpeedScaled,
                        velX,
                        velY,
                        maxForce * alignmentWeight * alignFactor
                    );
                    groupAccX += this.steerScratch[0];
                    groupAccY += this.steerScratch[1];
                }

                const desireX = cohX / neighborWeightTotal - headX;
                const desireY = cohY / neighborWeightTotal - headY;
                const centerDist = Math.hypot(desireX, desireY);
                if (centerDist > 0 && cohesionFactor > 0.01 && cohesionWeight > 0.01) {
                    const ease = Math.min(1.0, centerDist / visualRange);
                    this.limitSteer(
                        (desireX / centerDist) * maxSpeedScaled * ease,
                        (desireY / centerDist) * maxSpeedScaled * ease,
                        velX,
                        velY,
                        maxForce * cohesionWeight * cohesionFactor
                    );
                    groupAccX += this.steerScratch[0];
                    groupAccY += this.steerScratch[1];
                }
                this.cachedGroupForceX[fishIndex] += (groupAccX - this.cachedGroupForceX[fishIndex]) * 0.28;
                this.cachedGroupForceY[fishIndex] += (groupAccY - this.cachedGroupForceY[fishIndex]) * 0.28;
            } else {
                this.cachedGroupForceX[fishIndex] *= 0.88;
                this.cachedGroupForceY[fishIndex] *= 0.88;
            }
        }

        accX += this.cachedGroupForceX[fishIndex];
        accY += this.cachedGroupForceY[fishIndex];

        this.weavePhase[fishIndex] += 0.015 * deltaTime;
        const speed = Math.hypot(velX, velY);
        if (config.noiseScale > 0 && speed > 0.1) {
            const phase = this.weavePhase[fishIndex];
            const meander = Math.sin(phase * 0.71) * Math.cos(phase * 0.29);
            const gentleSway = meander * config.noiseScale * (1.0 - focusScalar * 0.82);
            const scaleFactor = (maxSpeedScaled * gentleSway) / speed;
            accX += -velY * scaleFactor;
            accY += velX * scaleFactor;
        }

        const tourIdx = this.tourIndex[fishIndex];
        const myRegion = this.regionId[fishIndex];
        this.catchupBoost[fishIndex] = 1.0;

        if (focusScalar > 0 && tourIdx >= 0 && tourIdx < fieldGrid.tours.length) {
            const tour = fieldGrid.tours[tourIdx];
            const isBg = this.isForeground[fishIndex] === 0;
            const lookAheadDist = (isBg ? Math.max(22, 46 * scale) : Math.max(14, 28 * scale)) * this.tourDirection[fishIndex];
            this.tourSegment[fishIndex] = sampleClosedTour(
                tour,
                this.tourOffset[fishIndex] + lookAheadDist,
                this.samplePoint,
                this.sampleNormal,
                this.tourSegment[fishIndex]
            );

            const tightSpread = isBg ? 6.0 : 4.5;
            const looseSpread = isBg ? 28.0 : 22.0;
            const tightWeave = (this.laneOffset[fishIndex] * 0.6 + Math.sin(this.weavePhase[fishIndex]) * 0.4) * tightSpread;
            const looseness = (1.0 - focusScalar) * looseSpread * this.laneOffset[fishIndex];
            const laneShift = tightWeave + looseness;
            const targetX = this.samplePoint[0] + this.sampleNormal[0] * laneShift;
            const targetY = this.samplePoint[1] + this.sampleNormal[1] * laneShift;

            const dxTarget = targetX - headX;
            const dyTarget = targetY - headY;
            const distTarget = Math.hypot(dxTarget, dyTarget);

            const farThreshold = Math.max(95, 160 * scale);
            const isFar = distTarget > farThreshold;
            const catchupFactor = isFar ? 0.15 : 1.0;
            if (isFar && distTarget > 1e-3) {
                const headingAlign = (dxTarget * velX + dyTarget * velY) / (distTarget * Math.max(0.1, speed));
                if (headingAlign > 0.4) {
                    const scaleNorm = Math.sqrt(Math.max(0.3, scale));
                    this.catchupBoost[fishIndex] = 1.0 + clamp(distTarget / 200, 0, 2.2) * focusScalar * headingAlign / scaleNorm;
                }
            }

            if (tour.totalLength > 1e-3) {
                const cruiseRate = (minSpeed + (maxSpeed - minSpeed) * 0.42) * scale;
                let nextOffset = this.tourOffset[fishIndex] + cruiseRate * this.tourDirection[fishIndex] * catchupFactor * deltaTime;
                nextOffset %= tour.totalLength;
                if (nextOffset < 0) nextOffset += tour.totalLength;
                this.tourOffset[fishIndex] = nextOffset;
            }

            if (distTarget > 2.0) {
                const pursuitGain = (2.2 + clamp(distTarget / (85 * scale), 0, 2.4)) * focusScalar * focusScalar;
                this.limitSteer(
                    (dxTarget / distTarget) * maxSpeedScaled * this.catchupBoost[fishIndex],
                    (dyTarget / distTarget) * maxSpeedScaled * this.catchupBoost[fishIndex],
                    velX,
                    velY,
                    maxForce * pursuitGain
                );
                accX += this.steerScratch[0];
                accY += this.steerScratch[1];
            }
        } else if (focusScalar > 0 && myRegion >= 0 && fieldGrid.regionField) {
            const rf = fieldGrid.regionField;
            const gx = clamp(((headX / fieldGrid.virtualWidth) * rf.cols) | 0, 0, rf.cols - 1);
            const gy = clamp(((headY / fieldGrid.virtualHeight) * rf.rows) | 0, 0, rf.rows - 1);
            const cellIdx = gy * rf.cols + gx;

            if (rf.labels[cellIdx] !== myRegion) {
                const dxHome = this.homeX[fishIndex] - headX;
                const dyHome = this.homeY[fishIndex] - headY;
                const distHome = Math.hypot(dxHome, dyHome);
                if (distHome > 2.0) {
                    const isFar = distHome > Math.max(95, 160 * scale);
                    if (isFar) {
                        const headingAlign = (dxHome * velX + dyHome * velY) / (distHome * Math.max(0.1, speed));
                        if (headingAlign > 0.4) {
                            const scaleNorm = Math.sqrt(Math.max(0.3, scale));
                            this.catchupBoost[fishIndex] = 1.0 + clamp(distHome / 200, 0, 2.0) * focusScalar * headingAlign / scaleNorm;
                        }
                    }
                    const returnGain = (2.0 + clamp(distHome / (100 * scale), 0, 2.2)) * focusScalar * focusScalar;
                    this.limitSteer(
                        (dxHome / distHome) * maxSpeedScaled * this.catchupBoost[fishIndex],
                        (dyHome / distHome) * maxSpeedScaled * this.catchupBoost[fishIndex],
                        velX,
                        velY,
                        maxForce * returnGain
                    );
                    accX += this.steerScratch[0];
                    accY += this.steerScratch[1];
                }
            } else {
                const localEdt = rf.edt[cellIdx];
                const wallBuffer = Math.max(24, 42 * scale);
                if (localEdt < wallBuffer) {
                    const edtAt = (c: number, r: number): number => {
                        if (c < 0 || c >= rf.cols || r < 0 || r >= rf.rows) return 0;
                        const i = r * rf.cols + c;
                        return rf.labels[i] === myRegion ? rf.edt[i] : 0;
                    };
                    const gradX = edtAt(gx + 1, gy) - edtAt(gx - 1, gy);
                    const gradY = edtAt(gx, gy + 1) - edtAt(gx, gy - 1);
                    const gradMag = Math.hypot(gradX, gradY);
                    if (gradMag > 1e-3) {
                        const wallDepth = 1.0 - localEdt / wallBuffer;
                        const wallGain = (0.55 + wallDepth * wallDepth * 2.2) * focusScalar * focusScalar;
                        this.limitSteer(
                            (gradX / gradMag) * maxSpeedScaled,
                            (gradY / gradMag) * maxSpeedScaled,
                            velX,
                            velY,
                            maxForce * wallGain
                        );
                        accX += this.steerScratch[0];
                        accY += this.steerScratch[1];
                    }
                }

                const coherency = rf.etfCoherency[cellIdx];
                if (coherency > 0.14) {
                    let tx = rf.etfX[cellIdx];
                    let ty = rf.etfY[cellIdx];
                    if (tx * velX + ty * velY < 0) {
                        tx = -tx;
                        ty = -ty;
                    }
                    this.limitSteer(
                        tx * maxSpeedScaled,
                        ty * maxSpeedScaled,
                        velX,
                        velY,
                        maxForce * coherency * 0.85 * focusScalar
                    );
                    accX += this.steerScratch[0];
                    accY += this.steerScratch[1];
                }

                const dxHome = this.homeX[fishIndex] - headX;
                const dyHome = this.homeY[fishIndex] - headY;
                const distHome = Math.hypot(dxHome, dyHome);
                const roamRadius = Math.max(145, 240 * scale);
                if (distHome > roamRadius) {
                    const excess = clamp((distHome - roamRadius) / roamRadius, 0, 1.0);
                    this.limitSteer(
                        (dxHome / distHome) * maxSpeedScaled,
                        (dyHome / distHome) * maxSpeedScaled,
                        velX,
                        velY,
                        maxForce * (0.35 + excess * 1.1) * focusScalar * focusScalar
                    );
                    accX += this.steerScratch[0];
                    accY += this.steerScratch[1];
                }
            }
        }

        const rawDirX = velX + accX * 4.2;
        const rawDirY = velY + accY * 4.2;
        const steerBlend = Math.min(1.0, 0.18 * deltaTime);
        this.desiredDirX[fishIndex] += (rawDirX - this.desiredDirX[fishIndex]) * steerBlend;
        this.desiredDirY[fishIndex] += (rawDirY - this.desiredDirY[fishIndex]) * steerBlend;
    }

    private integrateAndResolveSpine(fishIndex: number, deltaTime: number, config: FishConfig): void {
        const scale = this.scales[fishIndex];
        const baseJoint = fishIndex * SPINE_JOINT_COUNT;
        const focusScalar = clamp(config.mosaicFocus / 100.0, 0, 1);

        const boost = this.catchupBoost[fishIndex];
        const speedMult = Math.max(0.15, config.swimSpeed);
        const maxSpeedScaled = BASE_MAX_SPEED * speedMult * scale * boost;
        const minSpeedScaled = Math.min(maxSpeedScaled, BASE_MIN_SPEED * speedMult * scale * boost);

        let headAngle = this.headAngles[fishIndex];
        const desiredX = this.desiredDirX[fishIndex];
        const desiredY = this.desiredDirY[fishIndex];
        let turnDelta = 0;

        if (desiredX * desiredX + desiredY * desiredY > 1e-5) {
            turnDelta = wrapAngle(Math.atan2(desiredY, desiredX) - headAngle);
        }

        const absTurn = Math.abs(turnDelta);
        const isSharpTurn = absTurn > 0.95;
        const isCatchingUp = boost > 1.05;

        let burstRem = this.burstRemaining[fishIndex];
        let burstDur = this.burstDuration[fishIndex];
        let burstInt = this.burstIntensity[fishIndex];
        let coastRem = this.coastRemaining[fishIndex];
        let speed = this.speeds[fishIndex];

        if (burstRem <= 0) {
            coastRem -= deltaTime;
            if (isCatchingUp || coastRem <= 0 || speed <= minSpeedScaled * 1.03 || isSharpTurn) {
                burstDur = BURST_DURATION_MIN_FRAMES + Math.random() * (BURST_DURATION_MAX_FRAMES - BURST_DURATION_MIN_FRAMES);
                burstRem = burstDur;
                burstInt = isCatchingUp ? 0.95 : (isSharpTurn ? 0.72 : (0.48 + Math.random() * 0.36));
                coastRem = COAST_DURATION_MIN_FRAMES + Math.random() * (COAST_DURATION_MAX_FRAMES - COAST_DURATION_MIN_FRAMES);
            }
        }

        const isBursting = burstRem > 0;
        const sizeAgility = 1.0 / (0.72 + 0.28 * scale);
        const gaitTurnScale = isSharpTurn ? 1.15 : (isBursting ? 0.88 : 0.62);
        const maxOmega = MAX_ANGULAR_SPEED * sizeAgility * gaitTurnScale * (1.0 + focusScalar * 0.16);
        const turnGain = isSharpTurn ? 0.14 : 0.075;
        const targetOmega = clamp(turnDelta * turnGain * sizeAgility, -maxOmega, maxOmega);
        const damping = isSharpTurn ? TURN_ANGULAR_DAMPING : ANGULAR_DAMPING;

        let omega = this.angularVelocity[fishIndex];
        omega += (targetOmega - omega) * Math.min(1.0, damping * deltaTime);
        omega = clamp(omega, -maxOmega, maxOmega);
        this.angularVelocity[fishIndex] = omega;

        headAngle = wrapAngle(headAngle + omega * deltaTime);

        let targetTailEnergy = 0.14;
        if (isBursting) {
            const progress = 1.0 - burstRem / Math.max(1, burstDur);
            targetTailEnergy = Math.max(0.18, Math.sin(clamp(progress, 0, 1) * Math.PI) * burstInt);
            burstRem = Math.max(0, burstRem - deltaTime);
        }

        let tailEnergy = this.tailEnergy[fishIndex];
        const energyLerp = targetTailEnergy > tailEnergy ? 0.18 : 0.07;
        tailEnergy += (targetTailEnergy - tailEnergy) * Math.min(1.0, energyLerp * deltaTime);
        this.tailEnergy[fishIndex] = tailEnergy;

        const beatRate = (0.025 + CARP_TAIL_BEAT_RAD_PER_FRAME * tailEnergy) * (0.7 + 0.3 * speedMult);
        this.swimPhase[fishIndex] += beatRate * deltaTime;

        if (isBursting) {
            const strokePulse = 0.45 + 0.55 * Math.pow(Math.sin(this.swimPhase[fishIndex]), 2);
            const targetBurstSpeed = minSpeedScaled + (maxSpeedScaled - minSpeedScaled) * burstInt;
            speed += (targetBurstSpeed - speed) * Math.min(1.0, 0.14 * tailEnergy * strokePulse * deltaTime);
        } else {
            speed *= Math.max(0.5, 1.0 - COAST_DRAG * deltaTime);
        }

        if (absTurn > 0.45 && !isCatchingUp) {
            const minBrake = this.isForeground[fishIndex] === 1 ? 0.28 : 0.38;
            const turnBrake = clamp(1.0 - (absTurn - 0.45) * 0.48, minBrake, 1.0);
            const brakedTarget = maxSpeedScaled * turnBrake;
            if (speed > brakedTarget) {
                speed += (brakedTarget - speed) * Math.min(1.0, 0.14 * deltaTime);
            }
        }

        const effectiveMinSpeed = absTurn > 0.65 && !isCatchingUp
            ? minSpeedScaled * (this.isForeground[fishIndex] === 1 ? 0.36 : 0.48)
            : minSpeedScaled;
        speed = clamp(speed, effectiveMinSpeed, maxSpeedScaled);

        this.burstRemaining[fishIndex] = burstRem;
        this.burstDuration[fishIndex] = burstDur;
        this.burstIntensity[fishIndex] = burstInt;
        this.coastRemaining[fishIndex] = coastRem;
        this.speeds[fishIndex] = speed;

        const headCos = Math.cos(headAngle);
        const headSin = Math.sin(headAngle);
        const velX = headCos * speed;
        const velY = headSin * speed;

        this.velocityX[fishIndex] = velX;
        this.velocityY[fishIndex] = velY;
        this.headAngles[fishIndex] = headAngle;
        let prevX = this.jointX[baseJoint] + velX * deltaTime;
        let prevY = this.jointY[baseJoint] + velY * deltaTime;
        this.jointX[baseJoint] = prevX;
        this.jointY[baseJoint] = prevY;

        const spacing = BASE_JOINT_SPACING * scale;
        const waveAmplitude = SWIM_BURST_AMPLITUDE * tailEnergy;
        const turnCurveBias = clamp(omega * 2.4, -0.09, 0.09);
        const rearStartPhase = this.swimPhase[fishIndex] - 5 * SWIM_WAVE_SPATIAL_STEP;
        let waveSin = Math.sin(rearStartPhase);
        let waveCos = Math.cos(rearStartPhase);

        let refCos = headCos;
        let refSin = headSin;

        for (let j = 1; j < SPINE_JOINT_COUNT; j++) {
            const currIdx = baseJoint + j;
            const dx = prevX - this.jointX[currIdx];
            const dy = prevY - this.jointY[currIdx];
            const distSq = dx * dx + dy * dy;

            let ux = refCos;
            let uy = refSin;
            if (distSq > 1e-8) {
                const invDist = 1.0 / Math.sqrt(distSq);
                ux = dx * invDist;
                uy = dy * invDist;
            }

            const dot = ux * refCos + uy * refSin;
            const cosMax = this.cosMaxAngles[j];
            if (dot < cosMax) {
                const cross = refCos * uy - refSin * ux;
                const sinMax = cross >= 0 ? this.sinMaxAngles[j] : -this.sinMaxAngles[j];
                ux = refCos * cosMax - refSin * sinMax;
                uy = refSin * cosMax + refCos * sinMax;
            }

            if (j > 4) {
                const rearWeight = this.rearWaveWeight[j];
                const totalBias = (waveSin * waveAmplitude + turnCurveBias) * rearWeight;
                const invNorm = 1.0 - 0.5 * totalBias * totalBias;
                const nextUx = (ux - uy * totalBias) * invNorm;
                const nextUy = (uy + ux * totalBias) * invNorm;
                ux = nextUx;
                uy = nextUy;

                const nextWaveSin = waveSin * COS_WAVE_STEP - waveCos * SIN_WAVE_STEP;
                const nextWaveCos = waveCos * COS_WAVE_STEP + waveSin * SIN_WAVE_STEP;
                waveSin = nextWaveSin;
                waveCos = nextWaveCos;
            }

            prevX -= ux * spacing;
            prevY -= uy * spacing;
            this.jointX[currIdx] = prevX;
            this.jointY[currIdx] = prevY;
            refCos = ux;
            refSin = uy;

            if (j === 6) this.mid1Angles[fishIndex] = Math.atan2(uy, ux);
            else if (j === 7) this.mid2Angles[fishIndex] = Math.atan2(uy, ux);
            else if (j === 11) this.tailAngles[fishIndex] = Math.atan2(uy, ux);
        }
    }
}
