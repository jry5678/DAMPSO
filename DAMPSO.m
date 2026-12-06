function [final_error, curve_error, curve_FEs, actual_FEs, diagnostics, Gbest] = ...
    DAMPSO(func_num, dim, lb, ub, num_particles, max_FES, max_iteration)
% DAMPSO: multi-strategy PSO with a dual-layer adaptive mechanism.
% Modified variant: uniform initialization and linear PSO coefficients.
% See README for differences from the earlier implementation.
% One run on a CEC2017 function. All search evaluations share one budget.
% final_error and curve_error are reported after subtracting the CEC bias.
% curve_FEs contains the corresponding actual function evaluation counts.

if nargin < 6
    error('DAMPSO:BadInput', 'Six input arguments are required.');
end
if nargin < 7 || isempty(max_iteration)
    max_iteration = ceil(max_FES / num_particles);
end
if ~isscalar(func_num) || func_num < 1 || func_num > 30 || func_num ~= floor(func_num)
    error('DAMPSO:BadFunction', 'Invalid CEC2017 function number.');
end
if func_num == 2
    warning('DAMPSO:CEC2017F2', 'F2 is excluded from the reported comparisons.');
end
if ~(isscalar(dim) && dim > 0 && dim == floor(dim) && isscalar(num_particles) && num_particles >= 4 && num_particles == floor(num_particles))
    error('DAMPSO:BadDimension', 'Invalid dimension or population size.');
end
if ~(isscalar(max_FES) && max_FES == floor(max_FES) && max_FES >= num_particles)
    error('DAMPSO:BadBudget', 'The budget must include N initial evaluations.');
end
if ~(isscalar(max_iteration) && max_iteration >= 1 && max_iteration == floor(max_iteration))
    error('DAMPSO:BadIteration', 'Invalid iteration limit.');
end
if ~(isscalar(lb) && isscalar(ub) && lb < ub)
    error('DAMPSO:BadBounds', 'Invalid scalar bounds.');
end
if exist('cec17_func','file') == 0
    error('DAMPSO:MissingCEC2017', 'Add the CEC2017 evaluator and its data to the MATLAB path.');
end

N = num_particles;
Vmax = 0.2 * (ub - lb);
bias_val = 100 * func_num;

% Evaluation counter and best-so-far curve.
actual_FEs = 0;
curve_raw = nan(max_FES,1);
accepted_best = inf;
diagnostics = struct();
diagnostics.InitialFEs = 0;
diagnostics.RegularFEs = 0;
diagnostics.LevyFEs = 0;
diagnostics.LocalFEs = 0;
diagnostics.LocalFinalFEs = 0;
diagnostics.LevyEvents = 0;
diagnostics.LocalEvents = 0;
diagnostics.WeightUpdateEvents = 0;
diagnostics.StrategyAttempts = zeros(1,3);
diagnostics.StrategySuccesses = zeros(1,3);
diagnostics.CompletedGenerations = 0;
diagnostics.Budget = max_FES;
diagnostics.Bias = bias_val;

%% Random population initialization
X = lb + (ub-lb) * rand(N,dim);
fitness = zeros(N,1);
for i = 1:N
    fitness(i) = evalCEC(X(i,:), 'Initial');
end

V = zeros(N,dim);
Pbest = X;
Pbest_fit = fitness;
[gbestVal, gidx] = min(fitness);
Gbest = X(gidx,:);
markAcceptedBest(gbestVal);

% Elite archive and strategy selection statistics.
archive_size = 50;
elite_archive = repmat(Gbest, archive_size, 1);
elite_fitness = repmat(gbestVal, archive_size, 1);
strategy_weights = [1/3, 1/3, 1/3];
strategy_success = zeros(1,3);
strategy_attempts = zeros(1,3);
stagnation_counter = 0;

% SHADE success-history memories.
memory_size = 100;
memory_F = ones(memory_size,1) * 0.5;
memory_CR = ones(memory_size,1) * 0.5;
memory_pos = 1;

%% Main optimization loop
for iter = 1:max_iteration
    if actual_FEs >= max_FES
        break;
    end

    phase = iter / max_iteration;
    % Linear schedules within the ranges in Table 3(a).
    w = 0.9 - 0.5 * phase;
    c1 = 2.5 * (1-phase);
    c2 = 2.5 * phase;

    [elite_archive, elite_fitness] = update_archive(X, fitness, elite_archive, elite_fitness);
    success_F = [];
    success_CR = [];
    success_delta_fit = [];

    % Select and execute one search operator for each particle.
    for j = 1:N
        if actual_FEs >= max_FES
            break;
        end
        strategy_id = select_strategy(strategy_weights);
        [x_new, v_new, F_used, CR_used] = apply_hybrid_strategy( ...
            strategy_id, j, X, V, Pbest, Gbest, Pbest_fit, ...
            w, c1, c2, Vmax, dim, N, elite_archive, phase, elite_fitness, ...
            memory_F, memory_CR);

        x_new = boundary_reflect(x_new, lb, ub, dim);
        fit_new = evalCEC(x_new, 'Regular');

        % Greedy selection and operator performance feedback.
        if fit_new < fitness(j)
            improvement = (fitness(j)-fit_new) / (abs(fitness(j))+1e-10);
            strategy_success(strategy_id) = strategy_success(strategy_id) + improvement;
            diagnostics.StrategySuccesses(strategy_id) = diagnostics.StrategySuccesses(strategy_id) + 1;
            if strategy_id == 2 || strategy_id == 3
                success_F(end+1) = F_used;
                success_CR(end+1) = CR_used;
                success_delta_fit(end+1) = fitness(j)-fit_new;
            end
            X(j,:) = x_new;
            V(j,:) = v_new;
            fitness(j) = fit_new;
        end
        strategy_attempts(strategy_id) = strategy_attempts(strategy_id) + 1;
        diagnostics.StrategyAttempts(strategy_id) = diagnostics.StrategyAttempts(strategy_id) + 1;
        if fitness(j) < Pbest_fit(j)
            Pbest(j,:) = X(j,:);
            Pbest_fit(j) = fitness(j);
        end
        % Record the accepted best without changing the current Gbest.
        markAcceptedBest(min(Pbest_fit));
    end

    % Parameter layer: weighted Lehmer mean for F and arithmetic mean for CR.
    if ~isempty(success_F)
        weights = success_delta_fit ./ sum(success_delta_fit);
        mean_F = sum(weights .* (success_F.^2)) / sum(weights .* success_F);
        mean_CR = sum(weights .* success_CR);
        if isnan(mean_F) || isinf(mean_F) || mean_F <= 0
            mean_F = memory_F(memory_pos);
        end
        if isnan(mean_CR) || isinf(mean_CR)
            mean_CR = memory_CR(memory_pos);
        end
        memory_F(memory_pos) = mean_F;
        memory_CR(memory_pos) = mean_CR;
        memory_pos = memory_pos + 1;
        if memory_pos > memory_size
            memory_pos = 1;
        end
    end

    % Strategy layer: update selection probabilities every 50 generations.
    if mod(iter,50) == 0
        strategy_weights = update_weights(strategy_success, strategy_attempts);
        strategy_success = zeros(1,3);
        strategy_attempts = zeros(1,3);
        diagnostics.WeightUpdateEvents = diagnostics.WeightUpdateEvents + 1;
    end

    [cur_best, id_best] = min(Pbest_fit);
    if cur_best < gbestVal
        gbestVal = cur_best;
        Gbest = Pbest(id_best,:);
        stagnation_counter = 0;
    else
        stagnation_counter = stagnation_counter + 1;
    end
    markAcceptedBest(gbestVal);

    % Stage 1: Levy perturbation of the worst 10% after stagnation.
    if stagnation_counter > 100 && phase < 0.9 && actual_FEs < max_FES
        [~, worst_indices] = maxk(fitness, round(0.1*N));
        diagnostics.LevyEvents = diagnostics.LevyEvents + 1;
        for idx = worst_indices(:)'
            if actual_FEs >= max_FES
                break;
            end
            X(idx,:) = X(idx,:) + 0.01 * levy_flight(dim,1.5) .* (Gbest-X(idx,:));
            X(idx,:) = boundary_reflect(X(idx,:),lb,ub,dim);
            fitness(idx) = evalCEC(X(idx,:), 'Levy');
            % Personal-best updates remain in the regular particle loop.
        end
        stagnation_counter = 0;
    end

    % Stage 2: periodic Nelder-Mead refinement in the late search stage.
    if iter > 0.8*max_iteration && mod(iter,100)==0 && actual_FEs < max_FES
        diagnostics.LocalEvents = diagnostics.LocalEvents + 1;
        [Gbest_refined, gbestVal_refined] = localSearchBudgeted(Gbest,gbestVal);
        if gbestVal_refined < gbestVal
            gbestVal = gbestVal_refined;
            Gbest = Gbest_refined;
            markAcceptedBest(gbestVal);
        end
    end
    diagnostics.CompletedGenerations = iter;
end

%% Return optimization errors and check evaluation accounting
final_error = gbestVal - bias_val;
curve_FEs = (1:actual_FEs)';
curve_error = curve_raw(1:actual_FEs) - bias_val;

if actual_FEs ~= max_FES
    error('DAMPSO:BudgetNotReached', 'Used %d of %d evaluations. Check the iteration limit.', actual_FEs,max_FES);
end
if ~(isfinite(final_error) && isfinite(curve_error(end)))
    error('DAMPSO:InvalidResults','Nonfinite result or curve endpoint.');
end
if abs(final_error - curve_error(end)) > 1e-8 * max(1,abs(final_error))
    error('DAMPSO:CurveMismatch', 'The final error does not match the curve endpoint.');
end
diagnostics.ActualFEs = actual_FEs;
diagnostics.MaximumIteration = max_iteration;
diagnostics.TotalFEsByCategory = diagnostics.InitialFEs + diagnostics.RegularFEs + ...
    diagnostics.LevyFEs + diagnostics.LocalFEs + diagnostics.LocalFinalFEs;
if diagnostics.TotalFEsByCategory ~= actual_FEs
    error('DAMPSO:FEsMismatch', 'Evaluation counts do not match.');
end

    % Shared evaluator: every objective call consumes one evaluation.
    function f = evalCEC(x, category)
        if actual_FEs >= max_FES
            error('DAMPSO:BudgetExhausted', 'The evaluation budget is exhausted.');
        end
        f = cec17_func(x(:),func_num);
        if ~isscalar(f) || ~isfinite(f)
            error('DAMPSO:InvalidFitness', 'The objective must return a finite scalar.');
        end
        actual_FEs = actual_FEs + 1;
        switch category
            case 'Initial'
                diagnostics.InitialFEs = diagnostics.InitialFEs + 1;
                accepted_best = min(accepted_best,f);
            case 'Regular'
                diagnostics.RegularFEs = diagnostics.RegularFEs + 1;
            case 'Levy'
                diagnostics.LevyFEs = diagnostics.LevyFEs + 1;
            case 'Local'
                diagnostics.LocalFEs = diagnostics.LocalFEs + 1;
            case 'LocalFinal'
                diagnostics.LocalFinalFEs = diagnostics.LocalFinalFEs + 1;
            otherwise
                error('DAMPSO:UnknownCategory','Unknown evaluation category.');
        end
        curve_raw(actual_FEs) = accepted_best;
    end

    function markAcceptedBest(newBest)
        if newBest < accepted_best
            accepted_best = newBest;
            curve_raw(actual_FEs) = accepted_best;
        end
    end

    % Local search uses the same evaluation counter as the main algorithm.
    function [x_best, f_best] = localSearchBudgeted(x, f)
        x_best = x;
        f_best = f;
        remaining = max_FES - actual_FEs;
        if remaining <= 0
            return;
        end
        options = optimset('Display','off', 'MaxFunEvals',min(50*dim,remaining), ...
            'TolX',1e-12,'TolFun',1e-12);
        try
            [xr,~] = fminsearch(@(xc) evalCEC(xc,'Local'),x',options);
            xr = max(min(xr',ub),lb);
            if actual_FEs < max_FES
                fc = evalCEC(xr,'LocalFinal');
                if fc < f
                    x_best = xr;
                    f_best = fc;
                end
            end
        catch ME
            if strcmp(ME.identifier,'DAMPSO:BudgetExhausted')
                return;
            end
            rethrow(ME);
        end
    end
end

%% Supporting search operations
function id = select_strategy(weights)
cum_weights = cumsum(weights);
rand_val = rand() * cum_weights(end);
id = find(cum_weights >= rand_val, 1);
end

function new_weights = update_weights(success, attempts)
success_rate = success ./ (attempts + 1e-10);
new_weights = success_rate + 0.01;
new_weights = new_weights / sum(new_weights);
end

function [archive, fit] = update_archive(X, fitness, archive, archive_fitness)
for i = 1:length(fitness)
    if fitness(i) < max(archive_fitness)
        [~, worst_idx] = max(archive_fitness);
        archive(worst_idx,:) = X(i,:);
        archive_fitness(worst_idx) = fitness(i);
    end
end
fit = archive_fitness;
end

% Random reflection followed by clipping to the bounds.
function x = boundary_reflect(x, lb, ub, dim)
for d = 1:dim
    if x(d) < lb
        x(d) = lb + rand() * (lb - x(d));
    elseif x(d) > ub
        x(d) = ub - rand() * (x(d) - ub);
    end
end
x = max(lb, min(ub, x));
end

function step = levy_flight(dim, beta)
sigma = (gamma(1+beta) * sin(pi*beta/2) / ...
    (gamma((1+beta)/2) * beta * 2^((beta-1)/2)))^(1/beta);
u = randn(1,dim) * sigma;
v = randn(1,dim);
step = u ./ (abs(v).^(1/beta));
end

function [x_new, v_new, F, CR] = apply_hybrid_strategy(strategy_id, j, X, V, Pbest, Gbest, Pbest_fit, ...
    w, c1, c2, Vmax, dim, N, elite_archive, phase, elite_fitness, memory_F, memory_CR)
x = X(j,:);
v = V(j,:);
x_new = x;
v_new = v;
F = NaN;
CR = NaN;

switch strategy_id
    case 1
        % Elite archive-based competitive-learning PSO.
        archive_size = size(elite_archive,1);
        idx1 = randi(archive_size);
        idx2 = randi(archive_size);
        if elite_fitness(idx1) < elite_fitness(idx2)
            elite_exemplar = elite_archive(idx1,:);
        else
            elite_exemplar = elite_archive(idx2,:);
        end
        v_new = w * v + c1 * rand(1,dim) .* (Pbest(j,:) - x) + ...
            c2 * rand(1,dim) .* (elite_exemplar - x);
        v_new = max(min(v_new,Vmax),-Vmax);
        x_new = x + v_new;

    case {2,3}
        % Sample DE parameters from the SHADE memories.
        mem_idx = randi(size(memory_F,1));
        mu_CR = memory_CR(mem_idx);
        mu_F = memory_F(mem_idx);
        CR = normrnd(mu_CR,0.1);
        CR = max(0,min(1,CR));
        F = mu_F + 0.1 * tan(pi * (rand() - 0.5));
        while F <= 0
            F = mu_F + 0.1 * tan(pi * (rand() - 0.5));
        end
        F = min(1,F);

        if strategy_id == 2
            % DE/rand/1.
            indices = randperm(N,3);
            mutant = X(indices(1),:) + F * (X(indices(2),:) - X(indices(3),:));
        else
            % DE/current-to-pbest/1: current particle is the base vector.
            [~, sorted_idx] = sort(Pbest_fit);
            p = max(0.05,0.2 * (1-phase));
            pbest_idx = sorted_idx(randi(max(1,ceil(p*N))));
            indices = randperm(N,2);
            mutant = x + F * (Pbest(pbest_idx,:) - x) + ...
                F * (X(indices(1),:) - X(indices(2),:));
        end

        % Binomial crossover; at least one coordinate comes from the mutant.
        x_new = x;
        j_rand = randi(dim);
        for d = 1:dim
            if rand() < CR || d == j_rand
                x_new(d) = mutant(d);
            end
        end
        v_new = zeros(1,dim);
end
end
