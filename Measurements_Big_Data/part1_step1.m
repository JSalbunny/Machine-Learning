% https://ZJ6BTG219NU00KX3.thingspeak.com/update.json
%write GET https://api.thingspeak.com/update.json?api_key=ZJ6BTG219NU00KX3&field1=0
%read GET https://api.thingspeak.com/channels/2387363/feeds.json?results=2

  a= 10*rand;  


thingSpeakURL = 'https://api.thingspeak.com/';
thingSpeakWriteURL = [thingSpeakURL 'update'];
writeApiKey = 'ILB0NB5YV7O9L56G';
fieldName = 'field1';
fieldValue = a;

response = webwrite(thingSpeakWriteURL,'api_key',writeApiKey,fieldName,fieldValue)







