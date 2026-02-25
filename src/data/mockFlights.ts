export interface Flight {
  id: string
  flightNumber: string
  airline: string
  origin: string
  destination: string
  status: 'On Time' | 'Delayed' | 'In Flight' | 'Landed' | 'Cancelled'
  scheduledDeparture: string
  estimatedArrival: string
}

export const mockFlights: Flight[] = [
  {
    id: '1',
    flightNumber: 'AA123',
    airline: 'American Airlines',
    origin: 'JFK',
    destination: 'LAX',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 08:00',
    estimatedArrival: '2024-01-15 11:30'
  },
  {
    id: '2',
    flightNumber: 'DL456',
    airline: 'Delta Airlines',
    origin: 'ATL',
    destination: 'ORD',
    status: 'Delayed',
    scheduledDeparture: '2024-01-15 09:15',
    estimatedArrival: '2024-01-15 10:45'
  },
  {
    id: '3',
    flightNumber: 'UA789',
    airline: 'United Airlines',
    origin: 'SFO',
    destination: 'DEN',
    status: 'In Flight',
    scheduledDeparture: '2024-01-15 07:30',
    estimatedArrival: '2024-01-15 10:00'
  },
  {
    id: '4',
    flightNumber: 'SW321',
    airline: 'Southwest Airlines',
    origin: 'LAS',
    destination: 'PHX',
    status: 'Landed',
    scheduledDeparture: '2024-01-15 06:00',
    estimatedArrival: '2024-01-15 07:15'
  },
  {
    id: '5',
    flightNumber: 'BA654',
    airline: 'British Airways',
    origin: 'LHR',
    destination: 'JFK',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 10:00',
    estimatedArrival: '2024-01-15 13:00'
  },
  {
    id: '6',
    flightNumber: 'AF987',
    airline: 'Air France',
    origin: 'CDG',
    destination: 'LAX',
    status: 'In Flight',
    scheduledDeparture: '2024-01-15 09:00',
    estimatedArrival: '2024-01-15 11:30'
  },
  {
    id: '7',
    flightNumber: 'LH246',
    airline: 'Lufthansa',
    origin: 'FRA',
    destination: 'ORD',
    status: 'Delayed',
    scheduledDeparture: '2024-01-15 11:00',
    estimatedArrival: '2024-01-15 13:30'
  },
  {
    id: '8',
    flightNumber: 'AA456',
    airline: 'American Airlines',
    origin: 'DFW',
    destination: 'MIA',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 12:00',
    estimatedArrival: '2024-01-15 15:30'
  },
  {
    id: '9',
    flightNumber: 'DL789',
    airline: 'Delta Airlines',
    origin: 'SEA',
    destination: 'MSP',
    status: 'Landed',
    scheduledDeparture: '2024-01-15 08:00',
    estimatedArrival: '2024-01-15 11:00'
  },
  {
    id: '10',
    flightNumber: 'UA321',
    airline: 'United Airlines',
    origin: 'IAH',
    destination: 'EWR',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 13:00',
    estimatedArrival: '2024-01-15 17:30'
  },
  {
    id: '11',
    flightNumber: 'SW654',
    airline: 'Southwest Airlines',
    origin: 'MDW',
    destination: 'STL',
    status: 'In Flight',
    scheduledDeparture: '2024-01-15 14:00',
    estimatedArrival: '2024-01-15 15:15'
  },
  {
    id: '12',
    flightNumber: 'BA987',
    airline: 'British Airways',
    origin: 'JFK',
    destination: 'LHR',
    status: 'Cancelled',
    scheduledDeparture: '2024-01-15 15:00',
    estimatedArrival: '2024-01-15 03:00'
  },
  {
    id: '13',
    flightNumber: 'AF246',
    airline: 'Air France',
    origin: 'LAX',
    destination: 'CDG',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 16:00',
    estimatedArrival: '2024-01-15 11:00'
  },
  {
    id: '14',
    flightNumber: 'LH123',
    airline: 'Lufthansa',
    origin: 'MUC',
    destination: 'SFO',
    status: 'Delayed',
    scheduledDeparture: '2024-01-15 17:00',
    estimatedArrival: '2024-01-15 19:00'
  },
  {
    id: '15',
    flightNumber: 'AA789',
    airline: 'American Airlines',
    origin: 'LAX',
    destination: 'HNL',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 18:00',
    estimatedArrival: '2024-01-15 20:30'
  },
  {
    id: '16',
    flightNumber: 'DL321',
    airline: 'Delta Airlines',
    origin: 'BOS',
    destination: 'ATL',
    status: 'Landed',
    scheduledDeparture: '2024-01-15 10:00',
    estimatedArrival: '2024-01-15 13:00'
  },
  {
    id: '17',
    flightNumber: 'UA654',
    airline: 'United Airlines',
    origin: 'DEN',
    destination: 'SFO',
    status: 'In Flight',
    scheduledDeparture: '2024-01-15 19:00',
    estimatedArrival: '2024-01-15 20:00'
  },
  {
    id: '18',
    flightNumber: 'SW987',
    airline: 'Southwest Airlines',
    origin: 'PHX',
    destination: 'SAN',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 20:00',
    estimatedArrival: '2024-01-15 21:00'
  },
  {
    id: '19',
    flightNumber: 'BA246',
    airline: 'British Airways',
    origin: 'ORD',
    destination: 'LHR',
    status: 'Delayed',
    scheduledDeparture: '2024-01-15 21:00',
    estimatedArrival: '2024-01-15 09:00'
  },
  {
    id: '20',
    flightNumber: 'AF123',
    airline: 'Air France',
    origin: 'JFK',
    destination: 'CDG',
    status: 'On Time',
    scheduledDeparture: '2024-01-15 22:00',
    estimatedArrival: '2024-01-15 11:00'
  }
]