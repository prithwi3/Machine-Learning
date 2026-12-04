%% GA Selection Method Comparison
% Function 2 - Drop-Wave

clc
clear
close all

%% Number of Independent Runs

Nruns = 25;


%% Default GA Parameters

MaxIter = 200;

NumPop = 50;

pcrossover = 0.6;

pmutation = 0.4;


%% Selection Methods

SelectionMethods = {'RWS','RS','TS'};

Results_Selection = zeros(3,4);


%% Run Each Selection Method

for k = 1:3

    Obj = zeros(Nruns,1);

    Time = zeros(Nruns,1);


    for r = 1:Nruns

        [~,Obj(r),Time(r)] = GA_Run(...
            MaxIter,...
            NumPop,...
            pcrossover,...
            pmutation,...
            SelectionMethods{k});

    end


    % Store results

    Results_Selection(k,1) = mean(Obj);

    Results_Selection(k,2) = std(Obj);

    Results_Selection(k,3) = mean(Time);

    Results_Selection(k,4) = std(Time);

end


%% Display Results

disp('Selection Method Comparison')

disp('Mean Obj | SD Obj | Mean Time | SD Time')

disp(Results_Selection)


%% Save Results

save GA_Selection_Results.mat Results_Selection SelectionMethods

disp('Results saved as GA_Selection_Results.mat')