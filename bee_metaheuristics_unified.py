import argparse
import csv
import math
import os
import random
import statistics
import sys
import time
import copy
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# OBJECTIVE FUNCTIONS
# ==========================================
class Ackley(object):
    def __init__(self,nfe=0):
        self.__name__="Ackley"; self.nfe=nfe; self.L=[-32.768]; self.U=[32.768]
    def f(self,vector):
        vector = np.array(vector); self.nfe+=1; dim=len(vector)
        t1=sum(vector[i]**2 for i in range(dim))
        t2=sum(math.cos(2*math.pi*vector[i]) for i in range(dim))
        return 20+math.e-20*math.exp((t1/dim)*-0.2)-math.exp(t2/dim)

class Griewank(object):
    def __init__(self,nfe=0):
        self.__name__="Griewank"; self.nfe=nfe; self.L=[-600]; self.U=[600]
    def f(self,vector):
        self.nfe+=1; dim=len(vector); vector = np.array(vector)
        t1=0; t2=1
        for i in range(dim):
            t1+=(vector[i]-100)**2
            t2=t2*math.cos((vector[i]-100)/((i+1)**0.5))
        return (t1/4000)-t2+1

class Michalewicz(object):
    def __init__(self,nfe=0):
        self.__name__="Michalewicz"; self.nfe=nfe; self.L=[0]; self.U=[math.pi]
    def f(self,vector):
        vector = np.array(vector); self.nfe+=1; dim=len(vector)
        OF=0
        for i in range(dim): OF-=math.sin(vector[i])*(math.sin(((i+1)*vector[i]**2)/math.pi))**20
        return OF

class Rastrigin(object):
    def __init__(self,nfe=0):
        self.__name__="Rastrigin"; self.nfe=nfe; self.L=[-5.12]; self.U=[5.12]
    def f(self,vector):
        self.nfe+=1; dim=len(vector); vector = np.array(vector); OF=0
        for i in range(dim): OF+=(vector[i]**2)-10*math.cos(2*math.pi*vector[i])+10
        return OF

class Rosenbrock(object):
    def __init__(self,nfe=0):
        self.__name__="Rosenbrock"; self.nfe=nfe; self.L=[-50]; self.U=[50]
    def f(self,vector):
        self.nfe+=1; dim=len(vector); vector = np.array(vector); OF=0
        for i in range(dim-1): OF+=(100*(vector[i+1]-(vector[i]**2))**2)+(vector[i]-1)**2
        return OF

class Schaffer(object):
    def __init__(self,nfe=0):
        self.__name__="Schaffer"; self.nfe=nfe; self.L=[-100]; self.U=[100]
    def f(self,vector):
        self.nfe+=1; dim=len(vector); vector = np.array(vector); y=0
        for i in range(dim): y+=vector[i]**2
        s=math.sin(y**0.5)
        return 0.5+(((s**2)-0.5)/(1+0.001*y)**2)

class Sphere(object):
    def __init__(self,nfe=0):
        self.__name__="Sphere"; self.nfe=nfe; self.L=[-100]; self.U=[100]
    def f(self,vector):
        self.nfe+=1; dim=len(vector); vector = np.array(vector); OF=0
        for i in range(dim): OF+=vector[i]**2
        return OF    

class Schwefel(object):
    def __init__(self,nfe=0):
        self.__name__="Schwefel"; self.nfe=nfe; self.L=[-500]; self.U=[500]
    def f(self,vector):
        self.nfe+=1; dim=len(vector); vector = np.array(vector); OF=0
        for i in range(dim): OF+=-vector[i]*math.sin((abs(vector[i]))**0.5)
        return 418.9829*dim-OF

class Weierstrass(object):
    def __init__(self,nfe=0):
        self.__name__="Weierstrass"; self.nfe=nfe; self.L=[-0.5]; self.U=[0.5]
    def f(self,vector):
        self.nfe+=1; dim=len(vector); vector = np.array(vector)
        a=0.5; b=3; OF=0
        for i in range(dim):
            t1=0
            for k in range(21): t1+=(a**k)*math.cos((2*math.pi*(b**k))*(vector[i]+0.5))
            OF+=t1
        t2=sum((a**k)*math.cos(math.pi*(b**k)) for k in range(21))
        return OF-dim*t2

class Constrained(object):    
    def __init__(self,nfe=0):
        self.__name__="Constrained"; self.nfe=nfe; self.L=[-6]; self.U=[6]   
    def f(self,vector):
        self.nfe+=1; vector = np.array(vector)
        g=5.062-vector[0]**2-(vector[1]-2.5)**2
        h=(vector[0]-0.05)**2+(vector[1]-2.5)**2-4.83688798
        OF=(((vector[0]**2)+vector[1]-11)**2)+(vector[0]+(vector[1]**2)-7)**2
        if h<0: OF+=5000+1000*abs(h)
        if g<0: OF+=5000+1000*abs(g)
        return OF        

# ==========================================
# ALGORITHMS (Full Implementation)
# ==========================================
class ABC(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_iterate',10000],['num_bees',100],['limit',None],['employee',50],['scout',1]]):
        self.algorithm_parameters=algorithm_parameters
        self.num_bees = self.algorithm_parameters[1][1]; self.L=lower_boundary; self.U=upper_boundary
        self.num_parameter=len(self.L); self.f=function; self.num_itt=self.algorithm_parameters[0][1]
        self.num_employees=int((self.algorithm_parameters[3][1]*self.num_bees)/100)
        self.num_onlookers=self.num_bees-self.num_employees; self.num_scouts=self.algorithm_parameters[4][1]
        self.limit = self.num_employees * self.num_parameter if self.algorithm_parameters[2][1] is None else self.algorithm_parameters[2][1]
    def run(self):
        self.report=[]; self.nfe=[]; self.population=[]; self.objectives=[]; self.counter=[0]*self.num_employees
        self.best = sys.float_info.max
        for i in range(self.num_employees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(v); self.objectives.append(self.f.f(v))
        for t in range(self.num_itt):
            index=self.objectives.index(min(self.objectives)); self.best=copy.deepcopy(self.objectives[index])
            self.report.append(self.best); self.nfe.append(self.f.nfe)
            for b in range(self.num_employees):
                employee=copy.deepcopy(self.population[b]); j=random.randint(0,self.num_parameter-1)
                index=b
                while index==b: index=random.randint(0,self.num_employees-1)
                employee[j]=self.population[b][j]+(random.random()-0.5)*2*abs(self.population[b][j]-self.population[index][j])
                employee=self.check_violation(employee)
                fit=self.f.f(employee)
                if fit<self.objectives[b]:
                    self.population[b]=copy.deepcopy(employee); self.objectives[b]=copy.deepcopy(fit); self.counter[b]=0
                else: self.counter[b]+=1
            minobj=min(self.objectives)
            normobj=[o+abs(minobj) if minobj<0 else o for o in self.objectives]
            maxnorm=max(normobj); normobj=[maxnorm-o+1 for o in normobj]
            sum_normobj=sum(normobj); prob=np.cumsum(normobj)/sum_normobj
            employees=copy.deepcopy(self.population); employees_fit=copy.deepcopy(self.objectives)
            for k in range(self.num_onlookers):
                rand=random.random(); b=0
                for i in range(1,self.num_employees):
                    if rand<=prob[i] and rand>prob[i-1]: b=i; break
                onlooker=copy.deepcopy(self.population[b]); j=random.randint(0,self.num_parameter-1)
                index=b
                while index==b: index=random.randint(0,self.num_employees-1)
                onlooker[j]=self.population[b][j]+(random.random()-0.5)*2*abs(self.population[b][j]-self.population[index][j])
                onlooker=self.check_violation(onlooker)
                fit=self.f.f(onlooker)
                if fit<employees_fit[b]:
                    employees[b]=copy.deepcopy(onlooker); employees_fit[b]=copy.deepcopy(fit); self.counter[b]=0
                else: self.counter[b]+=1
            self.population=copy.deepcopy(employees); self.objectives=copy.deepcopy(employees_fit)
            for k in range(self.num_scouts):
                index=self.counter.index(max(self.counter))
                if self.counter[index]>self.limit:
                    v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
                    self.population[index]=v; self.objectives[index]=self.f.f(v); self.counter[index]=0
    def check_violation(self,solution):
        return [max(self.L[i],min(self.U[i],solution[i])) for i in range(len(solution))]

class BA(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_iterate',500],['population',500],['elite_site',5],['selected_sites',15],['neighborhood_spread',0.01],['bees_around_elite_points',50],['bees_around_selected_points',30]]):
        self.algorithm_parameters=algorithm_parameters
        self.num_itt=self.algorithm_parameters[0][1]; self.num_bees=self.algorithm_parameters[1][1]
        self.num_e=self.algorithm_parameters[2][1]; self.num_b=self.algorithm_parameters[3][1]
        self.s=self.algorithm_parameters[4][1]; self.num_en=self.algorithm_parameters[5][1]
        self.num_bn=self.algorithm_parameters[6][1]; self.L=lower_boundary; self.U=upper_boundary
        self.num_parameter=len(self.L); self.f=function
    def run(self):
        self.report=[]; self.nfe=[]; self.population=[]; self.objectives=[]; self.best=sys.float_info.max
        for i in range(self.num_bees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(v); self.objectives.append(self.f.f(v))
        for t in range(self.num_itt):
            sorted_pairs=sorted(zip(self.objectives,self.population),key=lambda p:p[0])
            self.objectives=[p[0] for p in sorted_pairs]; self.population=[p[1] for p in sorted_pairs]
            for i in range(self.num_e):
                for n in range(self.num_en):
                    v=self.check_violation([self.population[i][j]-0.5*self.s+random.random()*self.s for j in range(self.num_parameter)])
                    if self.f.f(v)<self.objectives[i]: self.population[i]=v; self.objectives[i]=self.f.f(v)
            for i in range(self.num_e,self.num_b):
                for n in range(self.num_bn):
                    v=self.check_violation([self.population[i][j]-0.5*self.s+random.random()*self.s for j in range(self.num_parameter)])
                    if self.f.f(v)<self.objectives[i]: self.population[i]=v; self.objectives[i]=self.f.f(v)
            for i in range(self.num_b,self.num_bees):
                v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
                self.population[i]=v; self.objectives[i]=self.f.f(v)
            self.best=self.objectives[0]; self.report.append(self.best); self.nfe.append(self.f.nfe)
    def check_violation(self,solution):
        return [max(self.L[i],min(self.U[i],solution[i])) for i in range(len(solution))]

class BCO(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['NP',1],['num_iterate',10000],['num_bees',50],['chi',0.998],['gamma',0.001],['Nc',50]]):
        self.num_bees=algorithm_parameters[2][1]; self.L=lower_boundary; self.U=upper_boundary
        self.num_parameter=len(self.L); self.f=function; self.num_itt=algorithm_parameters[1][1]
        self.NP=algorithm_parameters[0][1]; self.chi=algorithm_parameters[3][1]
        self.gamma=algorithm_parameters[4][1]; self.Nc=algorithm_parameters[5][1]
    def run(self):
        self.population=[]; self.objectives=[]; self.report=[]; self.nfe=[]
        for i in range(self.num_bees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(v); self.objectives.append(self.f.f(v))
        self.best=min(self.objectives); self.d=[self.U[j]-self.L[j] for j in range(self.num_parameter)]
        for t in range(self.num_itt):
            normobj=[max(self.objectives)-o+1 for o in self.objectives]
            prob=np.cumsum(normobj)/sum(normobj)
            rand=random.random()*max(prob); index=0
            for i in range(1,self.num_bees):
                if rand<=prob[i] and rand>prob[i-1]: index=i; break
            for i in range(self.num_bees): self.population[i]=copy.deepcopy(self.population[index]); self.objectives[i]=copy.deepcopy(self.objectives[index])
            for k in range(self.NP):
                for b in range(self.num_bees):
                    j=random.randint(0,self.num_parameter-1)
                    for i in range(self.Nc):
                        if random.random()>0.5: self.population[b][j]+=random.random()*min(self.d[j],self.U[j]-self.population[b][j])
                        else: self.population[b][j]-=random.random()*min(self.d[j],self.population[b][j]-self.L[j])
                    self.population[b]=self.check_violation(self.population[b])
                for b in range(self.num_bees): self.objectives[b]=self.f.f(self.population[b])
                self.best=min(self.objectives); self.report.append(self.best); self.nfe.append(self.f.nfe)
                normobj=[max(self.objectives)-o+1 for o in self.objectives]
                maxn=max(normobj); prob=[math.exp(-(maxn-n)/maxn) for n in normobj]
                uncommitted=[i for i in range(self.num_bees) if random.random()>prob[i]]
                recruiter=[i for i in range(self.num_bees) if i not in uncommitted]
                if recruiter:
                    sum_normobj=sum(normobj[i] for i in recruiter)
                    cumprob=np.cumsum([normobj[i]/sum_normobj for i in recruiter])
                    for u in uncommitted:
                        r=random.random(); r_index=recruiter[0]
                        for i in range(1,len(recruiter)):
                            if r<=cumprob[i] and r>cumprob[i-1]: r_index=recruiter[i]; break
                        self.population[u]=copy.deepcopy(self.population[r_index]); self.objectives[u]=copy.deepcopy(self.objectives[r_index])
                for j in range(self.num_parameter):
                    self.d[j]*=self.chi
                    if self.d[j]<self.gamma: self.d[j]=self.U[j]-self.L[j]
    def check_violation(self,solution):
        return [max(self.L[i],min(self.U[i],solution[i])) for i in range(len(solution))]

class HBeeGA(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_iterate',1000],['num_bees',100],['mutation_probability',0.05],['brood_caring_probability',0.5],['spermatheca_size',30]]):
        self.num_bees=algorithm_parameters[1][1]; self.num_itt=algorithm_parameters[0][1]
        self.L=lower_boundary; self.U=upper_boundary; self.f=function
        self.m_p=algorithm_parameters[2][1]; self.bc_p=algorithm_parameters[3][1]
        self.sc_size=algorithm_parameters[4][1]; self.num_parameter=len(self.L)
    def run(self):
        self.report=[]; self.nfe=[]; self.population=[]; self.objectives=[]; self.best=sys.float_info.max
        for i in range(self.num_bees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(v); self.objectives.append(self.f.f(v))
        for t in range(self.num_itt):
            self.best=min(self.objectives); self.report.append(self.best); self.nfe.append(self.f.nfe)
            best_idx=self.objectives.index(self.best); queen=self.population[best_idx]
            spermatheca=[]
            for _ in range(self.sc_size):
                i1,i2=random.sample(range(self.num_bees),2)
                spermatheca.append(copy.deepcopy(self.population[i1] if self.objectives[i1]<self.objectives[i2] else self.population[i2]))
            new_pop=[]; new_obj=[]
            for i in range(self.num_bees):
                if random.random()<self.bc_p:
                    drone=random.choice(spermatheca); child=[queen[j] if random.random()<0.5 else drone[j] for j in range(self.num_parameter)]
                    if random.random()<self.m_p:
                        j=random.randint(0,self.num_parameter-1); child[j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
                    new_pop.append(child)
                else: new_pop.append([self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)])
            self.population=new_pop; self.objectives=[self.f.f(v) for v in new_pop]
    def check_violation(self,solution):
        return [max(self.L[i],min(self.U[i],solution[i])) for i in range(len(solution))]

class BS(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_function_evaluation',500000],['global_population_size',100],['local_population_size',100],['global_mutation_probability',0.05],['local_mutation_probability',0.5],['migration_threshold',5],['num_superior_chromosomes',3],['superior_chromosomes_threshold',20],['crossover_probability',0.5],['parents_portion',0.3],['alpha',0.4],['beta',0.4]]):
        self.L=lower_boundary; self.U=upper_boundary; self.num_parameter=len(self.L); self.f=function
        self.g_pop_s=algorithm_parameters[1][1]; self.l_pop_s=algorithm_parameters[2][1]
        self.g_mut_p=algorithm_parameters[3][1]; self.l_mut_p=algorithm_parameters[4][1]
        self.m_t=algorithm_parameters[5][1]; self.num_sc=algorithm_parameters[6][1]
        self.sc_t=algorithm_parameters[7][1]; self.num_g_parents=int(algorithm_parameters[9][1]*self.g_pop_s)
        self.num_l_parents=int(algorithm_parameters[9][1]*self.l_pop_s); self.pc=algorithm_parameters[8][1]
        self.total_NFE=algorithm_parameters[0][1]; self.alpha=algorithm_parameters[10][1]; self.beta=algorithm_parameters[11][1]
        if (self.g_pop_s-self.num_g_parents)%2!=0: self.g_pop_s+=1
        if (self.l_pop_s-self.num_l_parents)%2!=0: self.l_pop_s+=1
        self.l_condition=True; self.report=[]; self.nfe=[]; self.solution=[]; self.best=sys.float_info.max
    def run(self):
        self.global_GA()
        if self.l_condition: self.Local_search()
    def global_GA(self):
        self.g_population=[]; self.g_objectives=[]; self.msc=0; self.sc_counter=0; self.INFE=0
        self.superiors=[]; self.superiors_obj=[]
        for i in range(self.g_pop_s):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.g_population.append(v); self.g_objectives.append(self.f.f(v)); self.INFE+=1
        index=self.g_objectives.index(min(self.g_objectives))
        self.solution=copy.deepcopy(self.g_population[index]); self.best=copy.deepcopy(self.g_objectives[index])
        self.report.append(self.best); self.nfe.append(self.f.nfe)
        self.g_condition=True
        while self.g_condition:
            minobj=min(self.g_objectives)
            normobj=[o+abs(minobj) if minobj<0 else o for o in self.g_objectives]
            maxnorm=max(normobj); normobj=[maxnorm-o+1 for o in normobj]
            prob=np.cumsum(normobj)/sum(normobj)
            g_parents=[]; g_parents_obj=[]
            for k in range(self.num_g_parents):
                rand=random.random(); b=0
                for i in range(1,self.g_pop_s):
                    if rand<=prob[i] and rand>prob[i-1]: b=i; break
                g_parents.append(copy.deepcopy(self.g_population[b])); g_parents_obj.append(copy.deepcopy(self.g_objectives[b]))
            effective_parents=[]; parent_num=0
            while parent_num==0:
                for k in range(self.num_g_parents):
                    if random.random()<self.pc: effective_parents.append(g_parents[k])
                parent_num=len(effective_parents)
            for k in range(self.num_g_parents): self.g_population[k]=copy.deepcopy(g_parents[k]); self.g_objectives[k]=copy.deepcopy(g_parents_obj[k])
            for k in range(self.num_g_parents,self.g_pop_s,2):
                rand1=random.randint(0,parent_num-1); rand2=random.randint(0,parent_num-1)
                parent1=copy.deepcopy(effective_parents[rand1]); parent2=copy.deepcopy(effective_parents[rand2])
                child1=copy.deepcopy(parent1); child2=copy.deepcopy(parent2)
                for j in range(self.num_parameter):
                    if random.random()<0.5: child1[j]=copy.deepcopy(parent2[j]); child2[j]=copy.deepcopy(parent1[j])
                self.g_population[k]=copy.deepcopy(child1); self.g_population[k+1]=copy.deepcopy(child2)
            for k in range(self.num_g_parents,self.g_pop_s):
                for j in range(self.num_parameter):
                    if random.random()<=self.g_mut_p: self.g_population[k][j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
            for k in range(self.num_g_parents,self.g_pop_s):
                self.g_objectives[k]=self.f.f(self.g_population[k]); self.INFE+=1
            index=self.g_objectives.index(min(self.g_objectives))
            self.report.append(self.g_objectives[index]); self.nfe.append(self.f.nfe)
            if self.g_objectives[index]<self.best:
                self.solution=copy.deepcopy(self.g_population[index]); self.best=copy.deepcopy(self.g_objectives[index]); self.msc=0
            else:
                self.msc+=1
                if self.msc==self.sc_t:
                    self.superiors.append(self.solution); self.superiors_obj.append(self.best)
                    self.sc_counter+=1; self.msc=0
                    if self.sc_counter==self.num_sc: self.sc_counter=0; self.g_condition=False
            if self.INFE>=self.total_NFE: self.g_condition=False; self.l_condition=False
    def Local_search(self):
        self.l_populations=[[[None]*self.l_pop_s for _ in range(self.num_sc)]][0]
        self.l_objectives=[[[None]*self.l_pop_s for _ in range(self.num_sc)]][0]
        self.l_best=[sys.float_info.max]*self.num_sc; self.l_solution=[[None]]*self.num_sc
        self.mi=0
        for s in range(self.num_sc):
            self.l_populations[s][0]=copy.deepcopy(self.superiors[s]); self.l_objectives[s][0]=copy.deepcopy(self.superiors_obj[s])
            for i in range(1,self.l_pop_s):
                v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
                self.l_populations[s][i]=v
            for k in range(1,self.l_pop_s):
                child=copy.deepcopy(self.l_populations[s][k])
                for j in range(self.num_parameter):
                    if random.random()<0.5: child[j]=copy.deepcopy(self.l_populations[s][0][j])
                self.l_populations[s][k]=copy.deepcopy(child); self.l_objectives[s][k]=self.f.f(self.l_populations[s][k]); self.INFE+=1
            index=self.l_objectives[s].index(min(self.l_objectives[s])); self.l_solution[s]=copy.deepcopy(self.l_populations[s][index]); self.l_best[s]=copy.deepcopy(self.l_objectives[s][index])
        index=self.l_best.index(min(self.l_best)); self.report.append(self.l_best[index]); self.nfe.append(self.f.nfe)
        if self.l_best[index]<self.best: self.solution=copy.deepcopy(self.l_solution[index]); self.best=self.l_best[index]
        if self.INFE>=self.total_NFE: self.l_condition=False
        while self.l_condition:
            for s in range(self.num_sc):
                temp_pop=sorted(zip(self.l_objectives[s],self.l_populations[s]),key=lambda p:p[0])
                temp_obj=[p[0] for p in temp_pop]; temp_pop=[p[1] for p in temp_pop]
                simplex_c=[copy.deepcopy(temp_pop[i]) for i in range(3)]
                minobj=min(temp_obj); normobj=[o+abs(minobj) if minobj<0 else o for o in temp_obj]
                maxnorm=max(normobj); normobj=[maxnorm-o+1 for o in normobj]
                prob=np.cumsum(normobj)/sum(normobj)
                l_parents=[self.l_solution[s]]; l_parents_obj=[self.l_best[s]]
                for k in range(1,self.num_l_parents):
                    rand=random.random(); b=0
                    for i in range(1,self.l_pop_s):
                        if rand<=prob[i] and rand>prob[i-1]: b=i; break
                    l_parents.append(copy.deepcopy(temp_pop[b])); l_parents_obj.append(copy.deepcopy(temp_obj[b]))
                effective_parents=[]; parent_num=0
                while parent_num==0:
                    for k in range(self.num_l_parents):
                        if random.random()<self.pc: effective_parents.append(l_parents[k])
                    parent_num=len(effective_parents)
                for k in range(self.num_l_parents): temp_pop[k]=copy.deepcopy(l_parents[k])
                for k in range(self.num_l_parents,self.l_pop_s-2,2):
                    rand1=random.randint(0,parent_num-1); rand2=random.randint(0,parent_num-1)
                    child1=copy.deepcopy(effective_parents[rand1]); child2=copy.deepcopy(effective_parents[rand2])
                    for j in range(self.num_parameter):
                        if random.random()<0.5: child1[j]=copy.deepcopy(effective_parents[rand2][j]); child2[j]=copy.deepcopy(effective_parents[rand1][j])
                    temp_pop[k]=copy.deepcopy(child1); temp_pop[k+1]=copy.deepcopy(child2)
                for k in range(self.num_l_parents,self.l_pop_s-2):
                    for j in range(self.num_parameter):
                        if random.random()<=self.l_mut_p: temp_pop[k][j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
                self.l_populations[s]=copy.deepcopy(temp_pop)
            self.mi+=1
            if self.mi==self.m_t:
                for s in range(self.num_sc-1):
                    r1=random.randint(0,self.l_pop_s-3); r2=random.randint(0,self.l_pop_s-3)
                    self.l_populations[s+1][r2],self.l_populations[s][r1]=self.l_populations[s][r1],self.l_populations[s+1][r2]
                    self.l_objectives[s+1][r2],self.l_objectives[s][r1]=self.l_objectives[s][r1],self.l_objectives[s+1][r2]
                r1=random.randint(0,self.l_pop_s-3); r2=random.randint(0,self.l_pop_s-3)
                self.l_populations[0][r2],self.l_populations[self.num_sc-1][r1]=self.l_populations[self.num_sc-1][r1],self.l_populations[0][r2]
                self.l_objectives[0][r2],self.l_objectives[self.num_sc-1][r1]=self.l_objectives[self.num_sc-1][r1],self.l_objectives[0][r2]
            for s in range(self.num_sc):
                x1,x2,x3=self.simplex_c[s][0],self.simplex_c[s][1],self.simplex_c[s][2]
                x0=[(x1[j]+x2[j])/2 for j in range(self.num_parameter)]
                xref=[(1+self.alpha)*x0[j]-self.alpha*x3[j] for j in range(self.num_parameter)]
                xcount=[(1-self.beta)*x0[j]+self.beta*x3[j] for j in range(self.num_parameter)]
                xref=[max(self.L[j],min(self.U[j],xref[j])) for j in range(self.num_parameter)]
                xcount=[max(self.L[j],min(self.U[j],xcount[j])) for j in range(self.num_parameter)]
                self.l_populations[s][self.l_pop_s-2]=copy.deepcopy(xref); self.l_populations[s][self.l_pop_s-1]=copy.deepcopy(xcount)
                for k in range(self.num_l_parents,self.l_pop_s): self.l_objectives[s][k]=self.f.f(self.l_populations[s][k]); self.INFE+=1
                index=self.l_objectives[s].index(min(self.l_objectives[s])); self.l_solution[s]=copy.deepcopy(self.l_populations[s][index]); self.l_best[s]=copy.deepcopy(self.l_objectives[s][index])
            index=self.l_best.index(min(self.l_best)); self.report.append(self.l_best[index]); self.nfe.append(self.f.nfe)
            if self.l_best[index]<self.best: self.solution=copy.deepcopy(self.l_solution[index]); self.best=self.l_best[index]
            if self.INFE>=self.total_NFE: self.l_condition=False

class BSO(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_iterate',5000],['num_bees',100],['num_scouts',4],['num_foragers',48],['omega_e',0.5],['omega_b',0.5],['tau_max',1],['tau_min',0.1]]):
        self.num_bees=algorithm_parameters[1][1]; self.L=lower_boundary; self.U=upper_boundary; self.num_parameter=len(self.L); self.f=function
        self.num_itt=algorithm_parameters[0][1]; self.num_scouts=algorithm_parameters[2][1]; self.num_foragers=algorithm_parameters[3][1]
        self.omega_e=algorithm_parameters[4][1]; self.omega_b=algorithm_parameters[5][1]
        self.tau_max=algorithm_parameters[6][1]; self.tau_min=algorithm_parameters[7][1]
        self.tau_s=(self.tau_max-self.tau_min)/self.num_itt
    def run(self):
        self.population=[]; self.objectives=[]; self.b_pop=[]; self.b_obj=[]; self.best=sys.float_info.max
        self.report=[]; self.nfe=[]
        for i in range(self.num_bees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(copy.deepcopy(v)); self.b_pop.append(copy.deepcopy(v))
            self.objectives.append(self.f.f(v)); self.b_obj.append(copy.deepcopy(self.objectives[i]))
        for t in range(self.num_itt):
            sorted_pairs=sorted(zip(self.objectives,self.population),key=lambda p:p[0])
            self.objectives=[p[0] for p in sorted_pairs]; self.population=[p[1] for p in sorted_pairs]
            for i in range(self.num_foragers):
                if self.b_obj[i]>self.objectives[i]: self.b_pop[i]=copy.deepcopy(self.population[i]); self.b_obj[i]=copy.deepcopy(self.objectives[i])
                if self.best>self.b_obj[i]: self.best=copy.deepcopy(self.b_obj[i]); self.solution=copy.deepcopy(self.b_pop[i])
            self.report.append(self.best); self.nfe.append(self.f.nfe)
            for i in range(self.num_foragers):
                v=self.check_violation([self.population[i][j]+self.omega_b*random.random()*(self.b_pop[i][j]-self.population[i][j])+self.omega_e*random.random()*(self.solution[j]-self.population[i][j]) for j in range(self.num_parameter)])
                self.population[i]=copy.deepcopy(v); self.objectives[i]=self.f.f(self.population[i])
            minobj=min(self.objectives[:self.num_foragers]); normobj=[o+abs(minobj) if minobj<0 else o for o in self.objectives[:self.num_foragers]]
            maxnorm=max(normobj); normobj=[maxnorm-o+1 for o in normobj]; prob=np.cumsum(normobj)/sum(normobj)
            for i in range(self.num_foragers,self.num_bees-self.num_scouts):
                rand=random.random(); e=0
                for b in range(1,self.num_foragers):
                    if rand<=prob[b] and rand>prob[b-1]: e=b; break
                v=self.check_violation([self.population[i][j]+self.omega_e*random.random()*(self.population[e][j]-self.population[i][j]) for j in range(self.num_parameter)])
                self.population[i]=copy.deepcopy(v); self.objectives[i]=self.f.f(self.population[i])
            for i in range(self.num_bees-self.num_scouts,self.num_bees):
                v=self.check_violation([self.population[i][j]+(random.random()-0.5)*2*(self.tau_max-(self.tau_s*t)*(self.U[j]-self.L[j])) for j in range(self.num_parameter)])
                self.population[i]=copy.deepcopy(v); self.objectives[i]=self.f.f(self.population[i])
    def check_violation(self,solution):
        return [max(self.L[i],min(self.U[i],solution[i])) for i in range(len(solution))]

class FMBO(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_iterate',5000],['num_bees',100],['mutation_probability',0.3],['queen_speed_parameter',0.99],['spermatheca_size',4],['energy_decay_rate',0.001]]):
        self.num_bees=algorithm_parameters[1][1]; self.num_itt=algorithm_parameters[0][1]; self.L=lower_boundary; self.U=upper_boundary
        self.f=function; self.m_p=algorithm_parameters[2][1]; self.alpha=algorithm_parameters[3][1]
        self.sc_size=algorithm_parameters[4][1]; self.num_parameter=len(self.L)
        self.omega=1/(100*self.sc_size) if algorithm_parameters[5][1] is None else algorithm_parameters[5][1]
    def run(self):
        self.report=[]; self.nfe=[]; self.population=[]; self.objectives=[]; self.best_f=sys.float_info.max
        for i in range(self.num_bees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(v)
        for t in range(self.num_itt):
            for i in range(self.num_bees): self.objectives[i]=self.f.f(self.population[i])
            index=self.objectives.index(min(self.objectives))
            if self.objectives[index]<self.best_f: self.best_f=self.objectives[index]; self.best_P=copy.deepcopy(self.population[index])
            self.report.append(self.best_f); self.nfe.append(self.f.nfe)
            x=0; self.sc=[]
            while x<self.sc_size:
                v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
                self.sc.append(copy.deepcopy(v)); x+=1
            self.population=[]; self.objectives=[]
            for i in range(self.num_bees):
                c=random.randint(0,x-1); child=copy.deepcopy(self.best_P)
                for j in range(self.num_parameter):
                    if random.random()<=0.5: child[j]=copy.deepcopy(self.sc[c][j])
                for j in range(self.num_parameter):
                    if random.random()<=self.m_p: child[j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
                self.population.append(child)

class HBMO(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_iterate',2500],['num_bees',100],['mutation_probability',0.3],['queen_speed_parameter',0.99],['spermatheca_size',25],['energy_decay_rate',0.01]]):
        self.num_bees=algorithm_parameters[1][1]; self.num_itt=algorithm_parameters[0][1]; self.L=lower_boundary; self.U=upper_boundary
        self.f=function; self.m_p=algorithm_parameters[2][1]; self.alpha=algorithm_parameters[3][1]
        self.sc_size=algorithm_parameters[4][1]; self.num_parameter=len(self.L)
        self.omega=1/self.sc_size if algorithm_parameters[5][1] is None else algorithm_parameters[5][1]
    def run(self):
        self.report=[]; self.nfe=[]; self.population=[]; self.objectives=[]; self.best_f=sys.float_info.max; self.old_f=sys.float_info.max
        for i in range(self.num_bees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(v)
        for t in range(self.num_itt):
            for i in range(self.num_bees): self.objectives[i]=self.f.f(self.population[i])
            sorted_pairs=sorted(zip(self.objectives,self.population),key=lambda p:p[0])
            self.objectives=[p[0] for p in sorted_pairs]; self.population=[p[1] for p in sorted_pairs]
            if self.objectives[0]<self.best_f:
                self.old_f=self.best_f; self.best_f=self.objectives[0]; self.best_P=copy.deepcopy(self.population[0])
                self.population.pop(0); self.objectives.pop(0)
            else: self.old_f=self.best_f; self.old_P=copy.deepcopy(self.best_P)
            self.report.append(self.best_f); self.nfe.append(self.f.nfe)
            mating_flight = (abs(self.best_f-self.old_f)==0)
            energy=1; lambdaa=1; x=0; self.sc=[]
            while energy>0 and x<self.sc_size and mating_flight:
                v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
                energy-=self.omega; obj=self.f.f(v); d=obj-self.best_f; phi=math.exp(-abs(d)/lambdaa)
                if phi>=random.random(): lambdaa=self.alpha*lambdaa; self.sc.append(copy.deepcopy(v)); x+=1
            k=0
            for i in range(x,self.sc_size): self.sc.append(copy.deepcopy(self.population[k])); k+=1
            self.population=[]; self.objectives=[]
            for i in range(int(self.num_bees*0.5)):
                c=random.randint(0,self.sc_size-1); child=copy.deepcopy(self.best_P)
                for j in range(self.num_parameter):
                    if random.random()<=0.5: child[j]=copy.deepcopy(self.sc[c][j])
                for j in range(self.num_parameter):
                    if random.random()<=self.m_p: child[j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
                self.population.append(child)
            for i in range(int(self.num_bees*0.5),self.num_bees):
                child=copy.deepcopy(self.best_P)
                for j in range(self.num_parameter):
                    if random.random()<=self.m_p: child[j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
                self.population.append(child)

class MBO(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['num_iterate',5000],['num_bees',100],['mutation_probability',0.3],['queen_speed_parameter',0.99],['spermatheca_size',25],['energy_decay_rate',0.01]]):
        self.num_bees=algorithm_parameters[1][1]; self.num_itt=algorithm_parameters[0][1]; self.L=lower_boundary; self.U=upper_boundary
        self.f=function; self.m_p=algorithm_parameters[2][1]; self.alpha=algorithm_parameters[3][1]
        self.sc_size=algorithm_parameters[4][1]; self.num_parameter=len(self.L)
        self.omega=1/(100*self.sc_size) if algorithm_parameters[5][1] is None else algorithm_parameters[5][1]
    def run(self):
        self.report=[]; self.nfe=[]; self.population=[]; self.objectives=[]; self.best_f=sys.float_info.max
        for i in range(self.num_bees):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.population.append(v)
        for t in range(self.num_itt):
            for i in range(self.num_bees): self.objectives[i]=self.f.f(self.population[i])
            index=self.objectives.index(min(self.objectives))
            if self.objectives[index]<self.best_f: self.best_f=self.objectives[index]; self.best_P=copy.deepcopy(self.population[index])
            self.report.append(self.best_f); self.nfe.append(self.f.nfe)
            energy=1; lambdaa=1; x=0; self.sc=[]
            while energy>0 and x<self.sc_size:
                v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
                obj=self.f.f(v); d=obj-self.best_f; phi=math.exp(-abs(d)/lambdaa)
                if phi>=random.random(): self.sc.append(copy.deepcopy(v)); x+=1
                lambdaa=self.alpha*lambdaa; energy-=self.omega
            self.population=[]; self.objectives=[]
            if x!=0:
                for i in range(self.num_bees):
                    c=random.randint(0,x-1); child=copy.deepcopy(self.best_P)
                    for j in range(self.num_parameter):
                        if random.random()<=0.5: child[j]=copy.deepcopy(self.sc[c][j])
                    for j in range(self.num_parameter):
                        if random.random()<=self.m_p: child[j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
                    self.population.append(child)
            else:
                for i in range(self.num_bees):
                    child=copy.deepcopy(self.best_P)
                    for j in range(self.num_parameter):
                        if random.random()<=self.m_p: child[j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
                    self.population.append(child)

class QBE(object):
    def __init__(self,function,lower_boundary,upper_boundary,algorithm_parameters=[['iteration',10000],['population_size',100],['normal_mutation_rate',0.8],['normal_mutation_probability',0.05],['strong_mutation_probability',1],['crossover_probability',0.6],['parents_portion',0.3]]):
        self.L=lower_boundary; self.U=upper_boundary; self.num_parameter=len(self.L); self.f=function
        self.g_pop_s=algorithm_parameters[1][1]; self.n_mut_p=algorithm_parameters[3][1]; self.s_mut_p=algorithm_parameters[4][1]
        self.pc=algorithm_parameters[5][1]; self.num_itt=algorithm_parameters[0][1]; self.n_mut_r=algorithm_parameters[2][1]
        if self.g_pop_s%2!=0: self.g_pop_s+=1
        self.num_g_parents=int(algorithm_parameters[6][1]*self.g_pop_s); self.report=[]; self.nfe=[]
    def run(self):
        self.g_population=[]; self.g_objectives=[]; self.best=sys.float_info.max
        for i in range(self.g_pop_s):
            v=[self.L[j]+random.random()*(self.U[j]-self.L[j]) for j in range(self.num_parameter)]
            self.g_population.append(v); self.g_objectives.append(self.f.f(v))
        index=self.g_objectives.index(min(self.g_objectives)); self.queen_g=copy.deepcopy(self.g_population[index]); self.queen_f=copy.deepcopy(self.g_objectives[index])
        for t in range(self.num_itt):
            index=self.g_objectives.index(min(self.g_objectives))
            if self.queen_f>self.g_objectives[index]: self.queen_g=copy.deepcopy(self.g_population[index]); self.queen_f=copy.deepcopy(self.g_objectives[index])
            self.report.append(self.queen_f); self.nfe.append(self.f.nfe)
            minobj=min(self.g_objectives); normobj=[o+abs(minobj) if minobj<0 else o for o in self.g_objectives]
            maxnorm=max(normobj); normobj=[maxnorm-o+1 for o in normobj]; prob=np.cumsum(normobj)/sum(normobj)
            g_parents=[]; g_parents_obj=[]
            for k in range(int(self.num_g_parents/2)): g_parents.append(copy.deepcopy(self.queen_g)); g_parents_obj.append(copy.deepcopy(self.queen_f))
            for k in range(int(self.num_g_parents/2),self.num_g_parents):
                rand=random.random(); b=0
                for i in range(1,self.g_pop_s):
                    if rand<=prob[i] and rand>prob[i-1]: b=i; break
                g_parents.append(copy.deepcopy(self.g_population[b])); g_parents_obj.append(copy.deepcopy(self.g_objectives[b]))
            effective_parents=[]; parent_num=0
            while parent_num==0:
                for k in range(self.num_g_parents):
                    if random.random()<self.pc: effective_parents.append(g_parents[k])
                parent_num=len(effective_parents)
            for k in range(0,self.g_pop_s,2):
                rand1=random.randint(0,parent_num-1); rand2=random.randint(0,parent_num-1)
                child1=copy.deepcopy(effective_parents[rand1]); child2=copy.deepcopy(effective_parents[rand2])
                for j in range(self.num_parameter):
                    if random.random()<0.5: child1[j]=copy.deepcopy(effective_parents[rand2][j]); child2[j]=copy.deepcopy(effective_parents[rand1][j])
                self.g_population[k]=copy.deepcopy(child1); self.g_population[k+1]=copy.deepcopy(child2)
            for k in range(self.g_pop_s):
                prob_mut = self.n_mut_p if k <= (self.n_mut_r*self.g_pop_s) else self.s_mut_p
                for j in range(self.num_parameter):
                    if random.random()<=prob_mut: self.g_population[k][j]=self.L[j]+random.random()*(self.U[j]-self.L[j])
            for k in range(self.g_pop_s): self.g_objectives[k]=self.f.f(self.g_population[k])

ALGORITHMS = {"1": ABC, "2": BA, "3": BCO, "4": HBeeGA, "5": BS, "6": BSO, "7": FMBO, "8": HBMO, "9": MBO, "10": QBE}
FUNCTIONS = {"1": Ackley, "2": Griewank, "3": Michalewicz, "4": Rastrigin, "5": Rosenbrock, "6": Schaffer, "7": Sphere, "8": Schwefel, "9": Weierstrass, "10": Constrained}

# ==========================================
# STREAMLIT UI
# ==========================================
st.set_page_config(page_title="Bee Metaheuristics App", layout="wide")
st.title("🐝 Bee-Inspired Metaheuristics App")
st.markdown("تطبيق شامل لمقارنة الخوارزميات المستوحاة من النحل على دوال رياضية مختلفة.")

st.sidebar.header("⚙️ الإعدادات")

alg_keys = list(ALGORITHMS.keys())
func_keys = list(FUNCTIONS.keys())

selected_alg = st.sidebar.selectbox("اختر الخوارزمية:", alg_keys, format_func=lambda x: ALGORITHMS[x].__name__)
selected_func = st.sidebar.selectbox("اختر دالة الهدف:", func_keys, format_func=lambda x: FUNCTIONS[x].__name__)
dimension = st.sidebar.slider("عدد الأبعاد (Dimension):", min_value=2, max_value=100, value=30, step=1)
iterations = st.sidebar.slider("عدد التكرارات (Iterations):", min_value=100, max_value=5000, value=1000, step=100)
runs = st.sidebar.slider("عدد مرات التشغيل (Runs):", min_value=1, max_value=10, value=1, step=1)

if st.sidebar.button("🚀 تشغيل", use_container_width=True):
    
    # إعداد الباراميترز بناءً على الخوارزمية المختارة
    def get_params(alg_key, iters):
        if alg_key=="1": return [['num_iterate',iters],['num_bees',100],['limit',None],['employee',50],['scout',1]]
        if alg_key=="2": return [['num_iterate',iters],['population',500],['elite_site',5],['selected_sites',15],['neighborhood_spread',0.01],['bees_around_elite_points',50],['bees_around_selected_points',30]]
        if alg_key=="3": return [['NP',1],['num_iterate',iters],['num_bees',50],['chi',0.998],['gamma',0.001],['Nc',50]]
        if alg_key=="4": return [['num_iterate',iters],['num_bees',100],['mutation_probability',0.05],['brood_caring_probability',0.5],['spermatheca_size',30]]
        if alg_key=="5": return [['num_function_evaluation',iters*100],['global_population_size',100],['local_population_size',100],['global_mutation_probability',0.05],['local_mutation_probability',0.5],['migration_threshold',5],['num_superior_chromosomes',3],['superior_chromosomes_threshold',20],['crossover_probability',0.5],['parents_portion',0.3],['alpha',0.4],['beta',0.4]]
        if alg_key=="6": return [['num_iterate',iters],['num_bees',100],['num_scouts',4],['num_foragers',48],['omega_e',0.5],['omega_b',0.5],['tau_max',1],['tau_min',0.1]]
        if alg_key=="7": return [['num_iterate',iters],['num_bees',100],['mutation_probability',0.3],['queen_speed_parameter',0.99],['spermatheca_size',4],['energy_decay_rate',0.001]]
        if alg_key=="8": return [['num_iterate',iters],['num_bees',100],['mutation_probability',0.3],['queen_speed_parameter',0.99],['spermatheca_size',25],['energy_decay_rate',0.01]]
        if alg_key=="9": return [['num_iterate',iters],['num_bees',100],['mutation_probability',0.3],['queen_speed_parameter',0.99],['spermatheca_size',25],['energy_decay_rate',0.01]]
        if alg_key=="10": return [['iteration',iters],['population_size',100],['normal_mutation_rate',0.8],['normal_mutation_probability',0.05],['strong_mutation_probability',1],['crossover_probability',0.6],['parents_portion',0.3]]

    alg_class = ALGORITHMS[selected_alg]
    func_class = FUNCTIONS[selected_func]
    params = get_params(selected_alg, iterations)
    
    all_results = []
    convergence_data = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for r in range(runs):
        status_text.text(f"جاري التشغيل... الدورة {r+1} من {runs}")
        func = func_class()
        L = func.L * dimension
        U = func.U * dimension
        
        alg = alg_class(function=func, lower_boundary=L, upper_boundary=U, algorithm_parameters=params)
        
        start_time = time.time()
        alg.run()
        elapsed = time.time() - start_time
        
        all_results.append({
            "Run": r + 1,
            "Best Value": alg.best,
            "NFE": func.nfe,
            "Time (s)": round(elapsed, 2)
        })
        
        if r == 0:
            convergence_data = alg.report
            
        progress_bar.progress((r + 1) / runs)
        
    status_text.text("اكتمل التشغيل!")
    
    st.subheader("📊 النتائج")
    df = pd.DataFrame(all_results)
    st.dataframe(df, use_container_width=True)
    
    if runs > 1:
        st.markdown(f"**المتوسط (Mean):** `{df['Best Value'].mean():.4e}` | **الانحراف المعياري (Std):** `{df['Best Value'].std():.4e}` | **أفضل قيمة (Min):** `{df['Best Value'].min():.4e}`")
        
    st.subheader("📈 منحنى التقارب (Convergence Curve)")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(convergence_data, color='#1f77b4', linewidth=2)
    ax.set_title(f"{alg_class.__name__} on {func_class.__name__}", fontsize=14)
    ax.set_xlabel("التكرارات (Iterations)")
    ax.set_ylabel("أفضل قيمة (Best Value)")
    ax.set_yscale('log')
    ax.grid(True, linestyle='--', alpha=0.7)
    st.pyplot(fig)
