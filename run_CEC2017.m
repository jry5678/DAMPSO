% Example driver for the modified DAMPSO variant on CEC2017.
% Place the official cec17_func evaluator and input_data in the CEC directory.
% Run from that directory if the evaluator uses relative data paths.
clear; clc;

% Quick interface check by default. Change smoke_test to false for full runs.
smoke_test = true;
if smoke_test
    dimensions = 30;
    functions = 1;
    runs = 1;
    max_FES = 1500;
else
    dimensions = [30,50];
    functions = [1,3:30];
    runs = 30;
    max_FES = 50000;
end
N = 50;
lb = -100;
ub = 100;
max_iteration = ceil(max_FES/N);

% Example reproducible seed schedule, not a claim about historical seeds.
base_seed = 2026;
for dim = dimensions
    output_dir = sprintf('DAMPSO_modified_CEC2017_D%d_FEs%d',dim,max_FES);
    if ~exist(output_dir,'dir')
        mkdir(output_dir);
    end
    summary = zeros(numel(functions),5);
    for k = 1:numel(functions)
        fid = functions(k);
        errors = zeros(runs,1);
        curves = zeros(max_FES,runs);
        best_positions = zeros(runs,dim);
        seeds = zeros(runs,1);
        for run = 1:runs
            seeds(run) = base_seed + 100000*dim + 100*fid + run;
            rng(seeds(run),'twister');
            [errors(run), curve, fes, actual, info, bestX] = ...
                DAMPSO(fid,dim,lb,ub,N,max_FES,max_iteration);
            assert(actual == max_FES && numel(curve) == max_FES);
            assert(info.InitialFEs == N);
            assert(info.TotalFEsByCategory == actual);
            assert(isequal(fes,(1:max_FES)'));
            assert(all(isfinite(curve)) && all(diff(curve) <= 0));
            assert(abs(errors(run)-curve(end)) <= 1e-8*max(1,abs(errors(run))));
            curves(:,run) = curve;
            best_positions(run,:) = bestX;
            fprintf('D%d F%d Run %d/%d: %.8e, FEs = %d\n', ...
                dim,fid,run,runs,errors(run),actual);
        end
        summary(k,:) = [fid,min(errors),mean(errors),median(errors),std(errors)];
        Run = (1:runs)';
        writetable(table(Run,seeds,errors),fullfile(output_dir,sprintf('F%d_runs.csv',fid)));
        FEs = (1:max_FES)';
        Mean_Error = mean(curves,2);
        writetable(table(FEs,Mean_Error),fullfile(output_dir,sprintf('F%d_curve.csv',fid)));
        save(fullfile(output_dir,sprintf('F%d_results.mat',fid)), ...
            'curves','errors','seeds','best_positions','dim','fid','N','max_FES','max_iteration');
    end
    T = array2table(summary,'VariableNames', ...
        {'FuncID','Best_Error','Mean_Error','Median_Error','Std_Error'});
    writetable(T,fullfile(output_dir,'Summary.csv'));
end
