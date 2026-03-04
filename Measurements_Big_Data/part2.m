% https://ZJ6BTG219NU00KX3.thingspeak.com/update.json
%write GET https://api.thingspeak.com/update.json?api_key=ZJ6BTG219NU00KX3&field1=0
%read GET https://api.thingspeak.com/channels/2387363/feeds.json?results=2
clear;
dura = 200;  % duration

channelID = 2387363;
writeKey = 'ZJ6BTG219NU00KX3';

arplot = zeros(1,2);

d = daq("ni");
addinput(d, "Dev2","ai0","Voltage");
ai0.channel.inputrange = [-5 5];
d.Rate = 50000;
tempo = 5;
tic;

%while (toc < dura)
    
    Dev2_1 = read(d,seconds(tempo));
    
    array_fft = Dev2_1.Dev2_ai0;
    [f,P1] = FFT2(d.Rate, array_fft, tempo);
    
    arplot(1,:) = max_amp_finder(P1(1:25), tempo);
    f2 = arplot(1,2);
    f1 = arplot(1,1);
    
    
    response = thingSpeakWrite(channelID,[f1,f2],'WriteKey',writeKey)
    %pause (30)

%end


disp('While loop completed.');

function [f,P1]= FFT2(d_rate, array_fft, tempo)
y = fft(array_fft);
comprimento_sinal = tempo*d_rate;

magnitude = abs(y/comprimento_sinal);
P1=magnitude(1:comprimento_sinal/2+1);
P1(2:end-1)=2*P1(2:end-1);

f=d_rate/comprimento_sinal*(0:(comprimento_sinal/2));
end

function parametros = max_amp_finder(P1, tempo)
[~, indice] = max(P1(2:length(P1)));
addc = 0;
if indice <= 2
    for k = indice : (indice + 2)
        addc = addc +(P1(k) / sqrt(2))^2;
    end
else
    for k = (indice - 2 ):(indice + 2)
        addc = addc +(P1(k) / sqrt(2))^2;
    end
end
freq = indice *(1/tempo);
energia = sqrt(addc);
parametros(1)=freq;
parametros(2)=energia;
end


